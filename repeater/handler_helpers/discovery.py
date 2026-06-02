"""
Discovery request/response handling helper for pyMC Repeater.

This module handles the processing and response to discovery requests,
allowing other nodes to discover repeaters on the mesh network.
"""

import asyncio
import logging
import secrets
import time

from pymc_core.node.handlers.control import ControlHandler
from pymc_core.protocol.constants import ROUTE_TYPE_DIRECT

logger = logging.getLogger("DiscoveryHelper")

# Default upper bound (ms) for the randomized pre-send jitter applied to node
# discovery responses. A node-discover request is a broadcast that every
# in-range repeater answers at once, so without jitter they all transmit at the
# same engine-scheduled instant and collide. Mirrors the firmware, which spreads
# these replies deliberately (MyMesh.cpp:797, sendZeroHop with
# getRetransmitDelay*4). Safe to be generous: the requester's discovery window is
# 60s (firmware pending_discover_until = futureMillis(60000)).
DEFAULT_DISCOVERY_RESPONSE_JITTER_MS = 2000


class DiscoveryHelper:
    """Helper class for processing discovery requests in the repeater."""

    def __init__(
        self,
        local_identity,
        packet_injector=None,
        node_type: int = 2,
        log_fn=None,
        debug_log_fn=None,
        response_jitter_ms: int = DEFAULT_DISCOVERY_RESPONSE_JITTER_MS,
        storage=None,
        discovery_window_seconds: float = 60.0,
    ):
        """
        Initialize the discovery helper.

        Args:
            local_identity: The LocalIdentity instance for this repeater
            packet_injector: Callable to inject new packets into the router for sending
            node_type: Node type identifier (2 = Repeater)
            log_fn: Optional logging function for ControlHandler
            debug_log_fn: Optional logging for verbose ControlHandler messages (e.g. callback
                presence). Pass logger.debug to avoid INFO noise when forwarding to companions.
            response_jitter_ms: Upper bound (ms) for the randomized delay added before
                transmitting a discovery response, to avoid multiple repeaters colliding
                when answering the same broadcast. Set to 0 to disable (e.g. in tests).
            storage: Optional StorageCollector-like object used to record neighbors discovered
                from discovery responses through the same advert storage path.
            discovery_window_seconds: Time to keep response callbacks registered after sending
                an outbound neighbor discovery request.
        """
        self.local_identity = local_identity
        self.packet_injector = packet_injector  # Function to inject packets into router
        self.node_type = node_type
        self.response_jitter_ms = max(0, int(response_jitter_ms))
        self.storage = storage
        self.discovery_window_seconds = max(0.0, float(discovery_window_seconds))

        # Create ControlHandler internally as a parsing utility
        self.control_handler = ControlHandler(
            log_fn=log_fn or logger.info,
            debug_log_fn=debug_log_fn,
        )
        self._pending_tasks = set()

        # Set up the request callback
        self.control_handler.set_request_callback(self._on_discovery_request)
        logger.debug("Discovery handler initialized")

    def _track_task(self, task: asyncio.Task) -> None:
        self._pending_tasks.add(task)

        def _on_done(done_task: asyncio.Task) -> None:
            self._pending_tasks.discard(done_task)
            try:
                done_task.result()
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.error(f"Background discovery task failed: {e}", exc_info=True)

        task.add_done_callback(_on_done)

    def _on_discovery_request(self, request_data: dict) -> None:
        """
        Handle incoming discovery request.

        Args:
            request_data: Dictionary containing the parsed discovery request
        """
        try:
            tag = request_data.get("tag", 0)
            filter_byte = request_data.get("filter", 0)
            prefix_only = request_data.get("prefix_only", False)
            snr = request_data.get("snr", 0.0)
            rssi = request_data.get("rssi", 0)

            logger.info(
                f"Request: tag=0x{tag:08X}, filter=0x{filter_byte:02X}, "
                f"SNR={snr:+.1f}dB, RSSI={rssi}dBm"
            )

            # Check if filter matches our node type (repeater = 2, filter_mask = 0x04)
            filter_mask = 1 << self.node_type  # 1 << 2 = 0x04
            if (filter_byte & filter_mask) == 0:
                logger.debug("Filter doesn't match, ignoring")
                return

            logger.info("Sending response...")

            if self.local_identity:
                self._send_discovery_response(tag, self.node_type, snr, prefix_only)
            else:
                logger.warning("No local identity available for response")

        except Exception as e:
            logger.error(f"Error handling request: {e}")

    async def send_neighbor_discovery(self) -> bool:
        """Send a zero-hop repeater discovery request and record matching responses."""
        if not self.packet_injector:
            logger.warning("No packet injector available - discovery request not sent")
            return False

        tag = secrets.randbits(32)
        try:
            from pymc_core.protocol.packet_builder import PacketBuilder

            filter_mask = 1 << self.node_type

            request_packet = PacketBuilder.create_discovery_request(
                tag=tag,
                filter_mask=filter_mask,
                since=0,
                prefix_only=False,
            )

            self.control_handler.set_response_callback(
                tag,
                lambda response_data: self._on_discovery_response(tag, response_data),
            )

            success = await self.packet_injector(request_packet, wait_for_ack=False)
            if not success:
                self.control_handler.clear_response_callback(tag)
                logger.warning(f"Failed to send discovery request for tag 0x{tag:08X}")
                return False

            logger.info(f"Discovery request sent for tag 0x{tag:08X}")
            task = asyncio.create_task(self._clear_response_callback_after(tag))
            self._track_task(task)
            return True
        except Exception as e:
            self.control_handler.clear_response_callback(tag)
            logger.error(f"Error sending discovery request: {e}", exc_info=True)
            return False

    async def _clear_response_callback_after(self, tag: int) -> None:
        if self.discovery_window_seconds > 0:
            await asyncio.sleep(self.discovery_window_seconds)
        self.control_handler.clear_response_callback(tag)
        logger.debug(f"Cleared discovery response callback for tag 0x{tag:08X}")

    def _on_discovery_response(self, tag: int, response_data: dict) -> None:
        """Schedule storage of a valid repeater discovery response."""
        task = asyncio.create_task(self._record_discovered_neighbor(tag, response_data))
        self._track_task(task)

    async def _record_discovered_neighbor(self, tag: int, response_data: dict) -> None:
        try:
            if not response_data or not response_data.get("valid"):
                return

            node_type = response_data.get("node_type")
            if node_type != self.node_type:
                logger.debug(
                    "Ignoring discovery response for non-matching node type %s (tag 0x%08X)",
                    node_type,
                    tag,
                )
                return

            pub_key_bytes = response_data.get("pub_key_bytes") or b""
            if len(pub_key_bytes) < 32:
                logger.debug(
                    "Ignoring discovery response with short pubkey (%s bytes) for tag 0x%08X",
                    len(pub_key_bytes),
                    tag,
                )
                return

            pubkey = bytes(pub_key_bytes[:32]).hex()
            local_pubkey = (
                bytes(self.local_identity.get_public_key()[:32]).hex()
                if self.local_identity
                else None
            )
            if pubkey == local_pubkey:
                logger.debug("Ignoring own discovery response")
                return

            if not self.storage or not hasattr(self.storage, "record_advert"):
                logger.debug("No advert storage available for discovered neighbor")
                return

            neighbors = {}
            existing = {}
            if hasattr(self.storage, "get_neighbors"):
                try:
                    neighbors = await asyncio.to_thread(self.storage.get_neighbors)
                    existing = neighbors.get(pubkey, {}) if neighbors else {}
                except Exception as e:
                    logger.debug(f"Failed to load existing neighbor metadata: {e}")

            now = response_data.get("timestamp") or time.time()
            advert_record = {
                "timestamp": now,
                "pubkey": pubkey,
                "node_name": existing.get("node_name"),
                "is_repeater": True,
                "route_type": ROUTE_TYPE_DIRECT,
                "contact_type": existing.get("contact_type") or "REPEATER",
                "latitude": existing.get("latitude"),
                "longitude": existing.get("longitude"),
                "rssi": response_data.get("rssi"),
                "snr": response_data.get("response_snr"),
                "is_new_neighbor": pubkey not in neighbors,
                "zero_hop": True,
            }

            await asyncio.to_thread(self.storage.record_advert, advert_record)
            logger.info(f"Discovered zero-hop repeater neighbor: {pubkey[:16]}...")
        except Exception as e:
            logger.error(f"Error recording discovered neighbor: {e}", exc_info=True)

    def _send_discovery_response(
        self,
        tag: int,
        node_type: int,
        inbound_snr: float,
        prefix_only: bool,
    ) -> None:
        """
        Create and send a discovery response packet.

        Args:
            tag: The tag from the discovery request
            node_type: Node type identifier
            inbound_snr: SNR of the received request
            prefix_only: Whether to use prefix-only mode
        """
        try:
            our_pub_key = self.local_identity.get_public_key()

            from pymc_core.protocol.packet_builder import PacketBuilder

            response_packet = PacketBuilder.create_discovery_response(
                tag=tag,
                node_type=node_type,
                inbound_snr=inbound_snr,
                pub_key=our_pub_key,
                prefix_only=prefix_only,
            )

            # Send response via router injection
            if self.packet_injector:
                task = asyncio.create_task(self._send_packet_async(response_packet, tag))
                self._track_task(task)
            else:
                logger.warning("No packet injector available - discovery response not sent")

        except Exception as e:
            logger.error(f"Error creating discovery response: {e}")

    async def _send_packet_async(self, packet, tag: int) -> None:
        """
        Send a discovery response packet via router injection.

        Args:
            packet: The packet to send
            tag: The tag for logging purposes
        """
        try:
            # Randomized pre-send jitter so multiple repeaters answering the same
            # zero-hop discovery broadcast don't transmit at the same engine-scheduled
            # instant and collide (the engine's DIRECT delay is fixed, not random).
            # Mirrors firmware MyMesh.cpp:797. Uses secrets like the engine's TX jitter.
            if self.response_jitter_ms > 0:
                jitter_s = secrets.randbelow(self.response_jitter_ms + 1) / 1000.0
                if jitter_s > 0:
                    logger.debug(
                        f"Discovery response jitter {jitter_s * 1000:.0f}ms for tag 0x{tag:08X}"
                    )
                    await asyncio.sleep(jitter_s)

            success = await self.packet_injector(packet, wait_for_ack=False)
            if success:
                logger.info(f"Response sent for tag 0x{tag:08X}")
            else:
                logger.warning(f"Failed to send response for tag 0x{tag:08X}")
        except Exception as e:
            logger.error(f"Error sending response: {e}")
