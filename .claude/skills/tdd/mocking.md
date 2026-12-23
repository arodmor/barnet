# When to Mock

Mock at **system boundaries** only:

- External services (the Zotero API, a NegMAS mechanism behind the optional adapter)
- Time and randomness: pass a seeded `numpy.random.Generator` rather than mocking
- File system (sometimes): prefer pytest's `tmp_path`

Don't mock:

- Your own classes/modules
- Internal collaborators
- Anything you control

## Designing for Mockability

At system boundaries, design interfaces that are easy to substitute:

**1. Use dependency injection**

Pass external dependencies in rather than creating them internally:

```python
# Easy to substitute
def fetch_item(key: str, client: ZoteroClient) -> Item:
    return client.item(key)

# Hard to substitute
def fetch_item(key: str) -> Item:
    client = ZoteroClient(api_key=os.environ["ZOTERO_API_KEY"])
    return client.item(key)
```

**2. Prefer specific operations over a generic fetcher**

Create one function per external operation instead of one generic function with conditional logic:

```python
# GOOD: each operation is independently substitutable
class ZoteroClient(Protocol):
    def item(self, key: str) -> Item: ...
    def collection_items(self, collection: str) -> list[Item]: ...

# BAD: substitutes need conditional logic inside
class ZoteroClient(Protocol):
    def get(self, path: str, params: dict[str, str]) -> object: ...
```

The specific-operation approach means:
- Each substitute returns one specific shape
- No conditional logic in test setup
- Easier to see which operations a test exercises
- Type safety per operation
