"""
Test SharedMemory transaction support.

Tests verify that:
1. begin_transaction(), commit(), rollback() work correctly
2. Transaction isolation (pending writes not visible to main memory until commit)
3. Read-your-writes semantics within a transaction
4. Rollback restores original state
5. Context manager (with memory.transaction()) works
6. Async transaction methods work
7. Scoped views share transaction state
8. Error handling for invalid transaction operations
"""

import asyncio

import pytest

from framework.graph.node import (
    AsyncTransactionContext,
    SharedMemory,
    TransactionContext,
    TransactionError,
)


class TestBasicTransactions:
    """Test basic transaction operations."""

    def test_begin_commit_transaction(self):
        """Writes within a transaction are applied on commit."""
        memory = SharedMemory()
        memory.write("existing", "value")

        memory.begin_transaction()
        memory.write("key1", "value1")
        memory.write("key2", "value2")
        memory.commit()

        assert memory.read("key1") == "value1"
        assert memory.read("key2") == "value2"
        assert memory.read("existing") == "value"

    def test_begin_rollback_transaction(self):
        """Writes within a transaction are discarded on rollback."""
        memory = SharedMemory()
        memory.write("existing", "original")

        memory.begin_transaction()
        memory.write("existing", "modified")
        memory.write("new_key", "new_value")
        memory.rollback()

        assert memory.read("existing") == "original"
        assert memory.read("new_key") is None

    def test_read_your_writes_in_transaction(self):
        """Reads within a transaction see pending writes."""
        memory = SharedMemory()
        memory.write("key", "original")

        memory.begin_transaction()
        memory.write("key", "modified")
        assert memory.read("key") == "modified"  # See pending write

        memory.write("new_key", "new_value")
        assert memory.read("new_key") == "new_value"

        memory.rollback()
        assert memory.read("key") == "original"  # Back to original
        assert memory.read("new_key") is None

    def test_read_all_includes_pending_data(self):
        """read_all() returns pending writes during transaction."""
        memory = SharedMemory()
        memory.write("existing", "value")

        memory.begin_transaction()
        memory.write("new_key", "new_value")
        memory.write("existing", "modified")

        all_data = memory.read_all()
        assert all_data["existing"] == "modified"
        assert all_data["new_key"] == "new_value"

        memory.rollback()
        all_data = memory.read_all()
        assert all_data["existing"] == "value"
        assert "new_key" not in all_data

    def test_get_pending_changes(self):
        """get_pending_changes() returns only buffered writes."""
        memory = SharedMemory()
        memory.write("existing", "value")

        # Not in transaction - empty
        assert memory.get_pending_changes() == {}

        memory.begin_transaction()
        memory.write("key1", "value1")
        memory.write("key2", "value2")

        pending = memory.get_pending_changes()
        assert pending == {"key1": "value1", "key2": "value2"}
        assert "existing" not in pending

        memory.commit()
        assert memory.get_pending_changes() == {}


class TestTransactionErrors:
    """Test transaction error handling."""

    def test_double_begin_raises_error(self):
        """Cannot begin a transaction while one is active."""
        memory = SharedMemory()
        memory.begin_transaction()

        with pytest.raises(TransactionError) as exc_info:
            memory.begin_transaction()
        assert "Already in a transaction" in str(exc_info.value)

        memory.rollback()  # Clean up

    def test_commit_without_begin_raises_error(self):
        """Cannot commit without an active transaction."""
        memory = SharedMemory()

        with pytest.raises(TransactionError) as exc_info:
            memory.commit()
        assert "Not in a transaction" in str(exc_info.value)

    def test_rollback_without_begin_raises_error(self):
        """Cannot rollback without an active transaction."""
        memory = SharedMemory()

        with pytest.raises(TransactionError) as exc_info:
            memory.rollback()
        assert "Not in a transaction" in str(exc_info.value)


class TestTransactionContextManager:
    """Test the transaction context manager."""

    def test_context_manager_commits_on_success(self):
        """Context manager commits transaction on clean exit."""
        memory = SharedMemory()

        with memory.transaction():
            memory.write("key1", "value1")
            memory.write("key2", "value2")

        assert memory.read("key1") == "value1"
        assert memory.read("key2") == "value2"
        assert not memory.in_transaction

    def test_context_manager_rollback_on_exception(self):
        """Context manager rolls back transaction on exception."""
        memory = SharedMemory()
        memory.write("existing", "original")

        with pytest.raises(ValueError):
            with memory.transaction():
                memory.write("existing", "modified")
                memory.write("new_key", "new_value")
                raise ValueError("Test error")

        assert memory.read("existing") == "original"
        assert memory.read("new_key") is None
        assert not memory.in_transaction


class TestScopedViewsShareTransactionState:
    """Test that scoped views share transaction state."""

    def test_scoped_view_sees_parent_transaction(self):
        """Scoped view sees pending writes from parent transaction."""
        memory = SharedMemory()
        scoped = memory.with_permissions(
            read_keys=["key1", "key2", "key3"],
            write_keys=["key1", "key2"],
        )

        memory.begin_transaction()
        memory.write("key1", "value1")

        # Scoped view should see the pending write
        assert scoped.read("key1") == "value1"

        memory.commit()
        assert scoped.read("key1") == "value1"

    def test_scoped_view_writes_to_parent_transaction(self):
        """Scoped view writes buffer to parent transaction."""
        memory = SharedMemory()
        scoped = memory.with_permissions(
            read_keys=["key1", "key2"],
            write_keys=["key1", "key2"],
        )

        memory.begin_transaction()
        scoped.write("key1", "value1")

        # Parent should see the pending write
        assert memory.read("key1") == "value1"

        # After rollback, both see nothing
        memory.rollback()
        assert memory.read("key1") is None
        assert scoped.read("key1") is None


class TestAsyncTransactions:
    """Test async transaction methods."""

    @pytest.mark.asyncio
    async def test_async_begin_commit(self):
        """Async transaction methods work correctly."""
        memory = SharedMemory()

        await memory.begin_transaction_async()
        await memory.write_async("key1", "value1")
        await memory.commit_async()

        assert memory.read("key1") == "value1"

    @pytest.mark.asyncio
    async def test_async_begin_rollback(self):
        """Async rollback discards pending writes."""
        memory = SharedMemory()
        memory.write("existing", "original")

        await memory.begin_transaction_async()
        await memory.write_async("existing", "modified")
        await memory.rollback_async()

        assert memory.read("existing") == "original"

    @pytest.mark.asyncio
    async def test_async_context_manager_commits(self):
        """Async context manager commits on success."""
        memory = SharedMemory()

        async with memory.transaction_async():
            await memory.write_async("key1", "value1")
            await memory.write_async("key2", "value2")

        assert memory.read("key1") == "value1"
        assert memory.read("key2") == "value2"

    @pytest.mark.asyncio
    async def test_async_context_manager_rollback_on_exception(self):
        """Async context manager rolls back on exception."""
        memory = SharedMemory()
        memory.write("existing", "original")

        with pytest.raises(ValueError):
            async with memory.transaction_async():
                await memory.write_async("existing", "modified")
                raise ValueError("Test error")

        assert memory.read("existing") == "original"


class TestTransactionWithPermissions:
    """Test transactions with permission-restricted views."""

    def test_transaction_respects_write_permissions(self):
        """Transaction writes respect permission restrictions."""
        memory = SharedMemory()
        scoped = memory.with_permissions(
            read_keys=["allowed"],
            write_keys=["allowed"],
        )

        memory.begin_transaction()

        # Should be able to write allowed key
        scoped.write("allowed", "value")
        assert scoped.read("allowed") == "value"

        # Should raise for disallowed key
        with pytest.raises(PermissionError):
            scoped.write("not_allowed", "value")

        memory.commit()
        assert memory.read("allowed") == "value"

    def test_transaction_respects_read_permissions(self):
        """Transaction reads respect permission restrictions."""
        memory = SharedMemory()
        memory.write("secret", "hidden")

        scoped = memory.with_permissions(
            read_keys=["allowed"],
            write_keys=["allowed"],
        )

        memory.begin_transaction()
        memory.write("allowed", "visible")

        # Should read allowed key
        assert scoped.read("allowed") == "visible"

        # Should raise for disallowed key
        with pytest.raises(PermissionError):
            scoped.read("secret")

        memory.commit()


class TestInTransactionProperty:
    """Test the in_transaction property."""

    def test_in_transaction_false_by_default(self):
        """in_transaction is False when no transaction is active."""
        memory = SharedMemory()
        assert not memory.in_transaction

    def test_in_transaction_true_after_begin(self):
        """in_transaction is True after begin_transaction()."""
        memory = SharedMemory()
        memory.begin_transaction()
        assert memory.in_transaction
        memory.rollback()

    def test_in_transaction_false_after_commit(self):
        """in_transaction is False after commit()."""
        memory = SharedMemory()
        memory.begin_transaction()
        memory.commit()
        assert not memory.in_transaction

    def test_in_transaction_false_after_rollback(self):
        """in_transaction is False after rollback()."""
        memory = SharedMemory()
        memory.begin_transaction()
        memory.rollback()
        assert not memory.in_transaction


class TestMultipleTransactions:
    """Test multiple sequential transactions."""

    def test_multiple_sequential_transactions(self):
        """Can run multiple transactions in sequence."""
        memory = SharedMemory()

        # First transaction
        memory.begin_transaction()
        memory.write("key1", "value1")
        memory.commit()

        # Second transaction
        memory.begin_transaction()
        memory.write("key2", "value2")
        memory.commit()

        assert memory.read("key1") == "value1"
        assert memory.read("key2") == "value2"

    def test_transaction_after_rollback(self):
        """Can start a new transaction after rollback."""
        memory = SharedMemory()

        # First transaction - rolled back
        memory.begin_transaction()
        memory.write("key1", "rolled_back")
        memory.rollback()

        # Second transaction - committed
        memory.begin_transaction()
        memory.write("key1", "committed")
        memory.commit()

        assert memory.read("key1") == "committed"
