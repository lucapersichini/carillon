```python
class InsufficientFunds(Exception):
    pass


class Ledger:
    def __init__(self):
        # accounts: dict[str, dict] with keys 'balance', 'overdraft', 'history'
        self._accounts = {}
        # transaction stack: list of dicts representing saved states for rollback
        self._tx_stack = []

    def open(self, account: str, overdraft: int = 0) -> None:
        # Check order: unknown account -> KeyError; open existing -> ValueError; negative overdraft -> ValueError
        if account in self._accounts:
            raise ValueError("Account already exists")
        if overdraft < 0:
            raise ValueError("Overdraft limit must be non-negative")
        self._accounts[account] = {
            'balance': 0,
            'overdraft': overdraft,
            'history': []
        }

    def deposit(self, account: str, amount: int) -> None:
        if account not in self._accounts:
            raise KeyError(f"Unknown account: {account}")
        if amount <= 0:
            raise ValueError("Amount must be positive")
        self._apply_change(account, amount)

    def withdraw(self, account: str, amount: int) -> None:
        if account not in self._accounts:
            raise KeyError(f"Unknown account: {account}")
        if amount <= 0:
            raise ValueError("Amount must be positive")
        self._apply_change(account, -amount)

    def transfer(self, src: str, dst: str, amount: int) -> None:
        if src not in self._accounts:
            raise KeyError(f"Unknown account: {src}")
        if dst not in self._accounts:
            raise KeyError(f"Unknown account: {dst}")
        if src == dst:
            raise ValueError("Source and destination cannot be the same")
        if amount <= 0:
            raise ValueError("Amount must be positive")
        # Check overdraft for src first
        src_acct = self._accounts[src]
        if src_acct['balance'] - amount < -src_acct['overdraft']:
            raise InsufficientFunds("Insufficient funds for transfer")
        # Now apply both changes
        self._apply_change(src, -amount)
        self._apply_change(dst, amount)

    def set_overdraft(self, account: str, limit: int) -> None:
        if account not in self._accounts:
            raise KeyError(f"Unknown account: {account}")
        if limit < 0:
            raise ValueError("Overdraft limit must be non-negative")
        acct = self._accounts[account]
        if acct['balance'] < -limit:
            raise InsufficientFunds("Current balance exceeds new overdraft limit")
        acct['overdraft'] = limit

    def balance(self, account: str) -> int:
        if account not in self._accounts:
            raise KeyError(f"Unknown account: {account}")
        return self._accounts[account]['balance']

    def history(self, account: str) -> list:
        if account not in self._accounts:
            raise KeyError(f"Unknown account: {account}")
        return list(self._accounts[account]['history'])

    def begin(self) -> None:
        # Save the current state for potential rollback
        # We need to save deep copies of accounts and the transaction stack state
        saved_state = {
            'accounts': {
                name: {
                    'balance': acct['balance'],
                    'overdraft': acct['overdraft'],
                    'history': list(acct['history'])
                }
                for name, acct in self._accounts.items()
            },
            'account_set': set(self._accounts.keys()),
            'tx_stack_depth': len(self._tx_stack)
        }
        self._tx_stack.append(saved_state)

    def commit(self) -> None:
        if not self._tx_stack:
            raise RuntimeError("No open transaction to commit")
        self._tx_stack.pop()

    def rollback(self) -> None:
        if not self._tx_stack:
            raise RuntimeError("No open transaction to rollback")
        saved_state = self._tx_stack.pop()
        # Restore accounts
        self._accounts = saved_state['accounts']
        # Note: account_set is embedded in accounts dict keys, so restoring accounts dict is sufficient

    def _apply_change(self, account: str, amount: int) -> None:
        """Apply a balance change and record in history. Checks overdraft limits."""
        acct = self._accounts[account]
        new_balance = acct['balance'] + amount
        # Check overdraft limit
        if new_balance < -acct['overdraft']:
            raise InsufficientFunds("Insufficient funds")
        acct['balance'] = new_balance
        acct['history'].append(amount)
```