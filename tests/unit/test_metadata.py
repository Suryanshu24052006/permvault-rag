import pytest
from permvault_core.acl import AclContext, MissingAclError
from permvault_core.metadata import (
    ChunkRecord,
    DocumentRecord,
    MetadataStore,
    NotVisibleError,
    PageRecord,
)
from permvault_core.schemas import BBox

FINANCE = AclContext(tenant_id="acme", user_id="f", roles=frozenset({"finance"}))
INTERN = AclContext(tenant_id="acme", user_id="i", roles=frozenset({"intern"}))
GLOBEX = AclContext(tenant_id="globex", user_id="g", roles=frozenset({"finance"}))


def record(doc_id="d1", roles=("finance",), **overrides):
    chunk = ChunkRecord(
        f"{doc_id}-c1", 1, 0, "text", "Revenue", None, "Results", BBox(x0=0, y0=0, x1=1, y1=0.5)
    )
    fields = {
        "doc_id": doc_id,
        "tenant_id": "acme",
        "allowed_roles": frozenset(roles),
        "title": "Report",
        "source_sha256": "0" * 64,
        "parser_version": "test",
        "pages": [PageRecord(1, 612, 792, "p1.png")],
        "chunks": [chunk],
    }
    return DocumentRecord(**{**fields, **overrides})


@pytest.fixture
def store():
    store = MetadataStore(":memory:")
    store.replace_document(record())
    yield store
    store.close()


READS = [
    lambda s, ctx: s.outline(ctx, "d1"),
    lambda s, ctx: s.page(ctx, "d1", 1),
    lambda s, ctx: s.page_image_path(ctx, "d1", 1),
    lambda s, ctx: s.chunks_for_page(ctx, "d1", 1),
]


@pytest.mark.parametrize("read", READS)
def test_permitted_reader_sees_the_document(store, read):
    assert read(store, FINANCE)


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("ctx", [INTERN, GLOBEX])
def test_hidden_document_is_indistinguishable_from_missing(store, read, ctx):
    with pytest.raises(NotVisibleError) as hidden:
        read(store, ctx)
    store.replace_document(record("d1", tenant_id="nobody"))
    with pytest.raises(NotVisibleError) as gone:
        read(store, ctx)
    assert str(hidden.value) == str(gone.value)


def test_list_is_scoped(store):
    assert [d.doc_id for d in store.list_documents(FINANCE)] == ["d1"]
    assert store.list_documents(INTERN) == []
    assert store.list_documents(GLOBEX) == []


def test_reads_need_a_context(store):
    with pytest.raises(MissingAclError):
        store.list_documents(None)


@pytest.mark.parametrize("roles", [(), ("",), (" ",)])
def test_document_without_roles_is_refused(store, roles):
    with pytest.raises(ValueError, match="no roles"):
        store.replace_document(record("d2", roles=roles))


def test_role_names_are_data_not_sql(store):
    sneaky = AclContext(tenant_id="acme", user_id="x", roles=frozenset({"x') OR 1=1 --"}))
    assert store.list_documents(sneaky) == []


def test_replacing_a_document_replaces_its_roles(store):
    store.replace_document(record(roles=("intern",)))
    assert store.list_documents(FINANCE) == []
    assert len(store.list_documents(INTERN)) == 1
    assert [d.allowed_roles for d in store.lexical_docs()] == [frozenset({"intern"})]
