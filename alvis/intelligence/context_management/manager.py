"""Conversation state and deterministic context-window selection."""
from __future__ import annotations
from collections.abc import Iterable
from uuid import uuid4
from .budgeting import TokenCounter, estimate_utf8_tokens, message_token_cost
from .models import ContextMessage, ContextWindow, ConversationContext, utc_now

class ContextManager:
    """Manage transient conversation context without mixing in long-term memory.

    Selection keeps pinned and latest messages first, then fills remaining
    capacity by priority and recency. The returned messages retain original
    chronological order. Messages are never silently truncated.
    """
    def __init__(self, conversation_id: str | None = None, *,
                 token_counter: TokenCounter = estimate_utf8_tokens,
                 messages: Iterable[ContextMessage] = ()) -> None:
        if not callable(token_counter):
            raise TypeError("token_counter must be callable.")
        self.conversation_id = str(uuid4()) if conversation_id is None else conversation_id
        if not isinstance(self.conversation_id, str) or not self.conversation_id:
            raise ValueError("conversation_id must be a non-empty string.")
        self._token_counter = token_counter
        self._messages: list[ContextMessage] = []
        self._created_at = utc_now()
        self._updated_at = self._created_at
        for message in messages:
            self.add_message(message)

    @property
    def messages(self) -> tuple[ContextMessage, ...]:
        return tuple(self._messages)

    @property
    def message_count(self) -> int:
        return len(self._messages)

    def add_message(self, message: ContextMessage | None = None, *,
                    role: str | None = None, content: str | None = None,
                    metadata: dict | None = None, priority: int = 50,
                    pinned: bool = False, turn_index: int | None = None) -> ContextMessage:
        if message is None:
            if role is None or content is None:
                raise ValueError("provide a ContextMessage or both role and content.")
            message = ContextMessage(role=role, content=content, metadata=metadata if metadata is not None else {},
                                     priority=priority, pinned=pinned, turn_index=turn_index)
        elif any(value is not None for value in (role, content, metadata, turn_index)) or priority != 50 or pinned:
            raise ValueError("do not combine a ContextMessage with message fields.")
        if not isinstance(message, ContextMessage):
            raise TypeError("message must be a ContextMessage.")
        if any(existing.id == message.id for existing in self._messages):
            raise ValueError(f"duplicate message id: {message.id}")
        self._messages.append(message)
        self._updated_at = utc_now()
        return message

    def add_turn(self, user_text: str, assistant_text: str, *,
                 turn_index: int | None = None) -> tuple[ContextMessage, ContextMessage]:
        """Append a user/assistant pair after validating both messages."""
        user = ContextMessage(role="user", content=user_text, turn_index=turn_index)
        assistant = ContextMessage(role="assistant", content=assistant_text, turn_index=turn_index)
        self.add_message(user)
        self.add_message(assistant)
        return user, assistant

    def remove_message(self, message_id: str) -> bool:
        for index, message in enumerate(self._messages):
            if message.id == message_id:
                del self._messages[index]
                self._updated_at = utc_now()
                return True
        return False

    def clear(self) -> None:
        self._messages.clear()
        self._updated_at = utc_now()

    def snapshot(self) -> ConversationContext:
        return ConversationContext(conversation_id=self.conversation_id,
                                   messages=tuple(self._messages),
                                   created_at=self._created_at,
                                   updated_at=self._updated_at)

    def build_window(self, token_budget: int) -> ContextWindow:
        if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 0:
            raise ValueError("token_budget must be a non-negative integer.")
        if not self._messages:
            return ContextWindow((), (), 0, token_budget, False)
        costs = [message_token_cost(message, self._token_counter) for message in self._messages]
        latest_index = len(self._messages) - 1
        required = {i for i, message in enumerate(self._messages) if message.pinned}
        required.add(latest_index)
        selected: set[int] = set()
        total = 0
        # Pinned and latest messages survive even if that creates explicit overflow.
        for index in sorted(required):
            selected.add(index)
            total += costs[index]
        candidates = [i for i in range(len(self._messages)) if i not in selected]
        candidates.sort(key=lambda i: (self._messages[i].priority, i), reverse=True)
        for index in candidates:
            if total + costs[index] <= token_budget:
                selected.add(index)
                total += costs[index]
        ordered = tuple(self._messages[i] for i in sorted(selected))
        omitted = tuple(self._messages[i].id for i in range(len(self._messages)) if i not in selected)
        return ContextWindow(messages=ordered, omitted_message_ids=omitted,
                             estimated_tokens=total, token_budget=token_budget,
                             overflow=total > token_budget)
