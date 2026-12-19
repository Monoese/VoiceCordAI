"""Recordable Turn provider doubles with the production lifecycle contract."""

from unittest.mock import AsyncMock, MagicMock

from src.ai_services.interface import IRealtimeAIServiceManager, TurnSendResult


class FakeTurnManager(IRealtimeAIServiceManager):
    def __init__(self, *, connected=True, fmt=(24000, 1), result=TurnSendResult.SENT):
        self._processing_audio_format = self._response_audio_format = fmt
        self.connected = connected
        self.connect = AsyncMock(return_value=True)
        self.disconnect = AsyncMock()
        self.cancel_ongoing_response = AsyncMock(return_value=True)
        self.suppress_callbacks = MagicMock()
        self.suppress_owner = MagicMock(return_value=None)
        self.send_audio_turn = AsyncMock(return_value=result)
        self.set_turn_error_listener = MagicMock()
        self.aclose = AsyncMock()

    def is_connected(self):
        return self.connected

    # Concrete methods satisfy the ABC before instance mocks are installed.
    async def connect(self, on_connect, on_disconnect):
        return True

    async def disconnect(self):
        self.connected = False

    async def cancel_ongoing_response(self):
        return True

    async def send_audio_turn(self, audio_data, should_abort=None, *, owner_key=None):
        return TurnSendResult.SENT


def turn_manager_factory(**_kwargs):
    manager = FakeTurnManager(connected=False)

    async def connect(on_connect, on_disconnect):
        manager.connected = True
        return True

    async def disconnect():
        manager.connected = False

    manager.connect.side_effect = connect
    manager.disconnect.side_effect = disconnect
    return manager
