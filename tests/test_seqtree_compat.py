"""
Compatibility tests for SeqTree files saved before SeqTree became a subclass of hierarchicalsoftmax's TreeDict.

`testdata/seqtree-pre-treedict.st` is a frozen fixture saved with the pre-refactor `SeqTree(UserDict)`.
Its pickle references `corgi.seqtree.SeqTree` and `corgi.seqtree.SeqDetail`. Do not regenerate it.
It was built as follows:

1. An unindexed tree with nested nodes (up to three levels below the root) and accessions in partitions 0-4,
   some assigned to internal nodes.
2. Saved and reloaded, so the tree is indexed and read-only and every detail holds only a `node_id`.
3. Merged with a second SeqTree that shares the Bacteria/Firmicutes branch, adds Bacilli, Fungi and
   Virus/Caudovirales, adds new accessions in partitions 5 and 6, and overrides two existing accessions
   (`NC_000964.3` -> Bacilli, partition 6 and `NC_001133.9` -> Fungi, partition 2).
4. `set_partition("NC_00160*", 7)` and then saved.

`testdata/seqtree2.st` is an older fixture with the same pickle references.
"""
import pytest
from pathlib import Path
from typer.testing import CliRunner
from Bio import SeqIO
from hierarchicalsoftmax import SoftmaxNode
from hierarchicalsoftmax.treedict import TreeDict

from corgi.seqtree import SeqTree, SeqDetail, app

TEST_DATA = Path(__file__).parent / "testdata"
PRE_TREEDICT = TEST_DATA / "seqtree-pre-treedict.st"
SEQTREE2 = TEST_DATA / "seqtree2.st"

PRE_TREEDICT_EXPECTED = {
    "NC_000913.3": (0, "root/Bacteria/Proteobacteria/Gammaproteobacteria"),
    "NC_002695.2": (1, "root/Bacteria/Proteobacteria/Gammaproteobacteria"),
    "NC_003197.2": (2, "root/Bacteria/Proteobacteria"),
    "NC_000964.3": (6, "root/Bacteria/Firmicutes/Bacilli"),
    "NC_007795.1": (4, "root/Bacteria/Firmicutes"),
    "NC_001133.9": (2, "root/Eukaryota/Fungi"),
    "NC_037304.1": (1, "root/Eukaryota/Plantae"),
    "NC_003070.9": (2, "root/Eukaryota/Plantae"),
    "NC_000001.11": (3, "root/Eukaryota/Animalia/Chordata"),
    "NC_005089.1": (4, "root/Eukaryota/Animalia"),
    "NZ_CP009072.1": (0, "root/Bacteria"),
    "NC_001416.1": (5, "root/Virus/Caudovirales"),
    "NC_001604.1": (7, "root/Virus/Caudovirales"),
    "NC_045512.2": (5, "root/Virus"),
    "NC_009085.1": (1, "root/Bacteria/Firmicutes"),
}

PRE_TREEDICT_RENDER = """\
root
├── Bacteria
│   ├── Proteobacteria
│   │   └── Gammaproteobacteria
│   └── Firmicutes
│       └── Bacilli
├── Eukaryota
│   ├── Plantae
│   ├── Animalia
│   │   └── Chordata
│   └── Fungi
└── Virus
    └── Caudovirales"""


def _seqtree2_expected():
    # seqtree2.st has accessions named `<node>-<i>` with partition i % 5
    counts = {
        "bacteria/mycobacterium": 12,
        "bacteria/salmonella": 13,
        "plant/arabidopsis": 4,
        "plant/rice": 5,
        "plant": 2,
        "virus/rotavirus": 8,
        "virus/novovirus": 10,
        "virus": 4,
    }
    expected = {}
    for path, count in counts.items():
        name = path.split("/")[-1]
        for i in range(count):
            expected[f"{name}-{i}"] = (i % 5, f"root/{path}")
    return expected


SEQTREE2_RENDER = """\
root
├── bacteria
│   ├── mycobacterium
│   └── salmonella
├── plant
│   ├── arabidopsis
│   └── rice
└── virus
    ├── rotavirus
    └── novovirus"""


FIXTURES = {
    "pre-treedict": (PRE_TREEDICT, PRE_TREEDICT_EXPECTED, 8, PRE_TREEDICT_RENDER),
    "seqtree2": (SEQTREE2, _seqtree2_expected(), 9, SEQTREE2_RENDER),
}


@pytest.fixture(params=FIXTURES.keys())
def fixture(request):
    return FIXTURES[request.param]


def path_str(node: SoftmaxNode) -> str:
    return "/".join(n.name for n in node.path)


def assert_matches(seqtree, expected, layer_size, render):
    assert type(seqtree) is SeqTree
    assert type(seqtree.classification_tree) is SoftmaxNode
    assert all(type(detail) is SeqDetail for detail in seqtree.values())
    assert len(seqtree) == len(expected)
    assert set(seqtree) == set(expected)
    for accession, (partition, path) in expected.items():
        assert seqtree[accession].partition == partition, accession
        assert path_str(seqtree.node(accession)) == path, accession
        assert seqtree.node(accession).name == path.split("/")[-1]
    assert seqtree.classification_tree.layer_size == layer_size

    partitions = sorted({partition for partition, _ in expected.values()})
    assert sorted({detail.partition for detail in seqtree.values()}) == partitions
    for partition in partitions:
        assert set(seqtree.accessions(partition=partition)) == {
            accession for accession, (p, _) in expected.items() if p == partition
        }
    assert set(seqtree.accessions()) == set(expected)
    assert str(seqtree.render()) == render


def test_load_old_file(fixture):
    path, expected, layer_size, render = fixture
    seqtree = SeqTree.load(path)
    assert_matches(seqtree, expected, layer_size, render)
    # Freshly loaded details hold only the node ID
    assert all(detail.node is None and detail.node_id is not None for detail in seqtree.values())


def test_old_file_is_treedict(fixture):
    seqtree = SeqTree.load(fixture[0])
    assert isinstance(seqtree, TreeDict)


def test_round_trip(fixture, tmp_path):
    path, expected, layer_size, render = fixture
    seqtree = SeqTree.load(path)
    output = tmp_path / "round-trip.st"
    seqtree.save(output)
    restored = SeqTree.load(output)
    assert_matches(restored, expected, layer_size, render)


# ---------------------------------------------------------------------------
# CLI smoke tests against the frozen pre-refactor fixture
# ---------------------------------------------------------------------------

runner = CliRunner()


def invoke(*args):
    result = runner.invoke(app, [str(arg) for arg in args])
    assert result.exit_code == 0, (result.output, result.exception)
    return result


def test_cli_count():
    assert invoke("count", PRE_TREEDICT).output.strip() == "15"


def test_cli_accessions():
    assert set(invoke("accessions", PRE_TREEDICT).output.split()) == set(PRE_TREEDICT_EXPECTED)
    assert set(invoke("accessions", PRE_TREEDICT, "--partition", 5).output.split()) == {"NC_001416.1", "NC_045512.2"}


def test_cli_render(tmp_path):
    assert invoke("render", PRE_TREEDICT).output.strip() == PRE_TREEDICT_RENDER
    assert "Gammaproteobacteria (2)" in invoke("render", PRE_TREEDICT, "--count").output
    assert "Caudovirales 5->1; 7->1" in invoke("render", PRE_TREEDICT, "--partition-counts").output

    output = tmp_path / "tree.txt"
    result = invoke("render", PRE_TREEDICT, "--no-print", "--output", output, "--alphabetical")
    assert "Bacteria" not in result.output
    text = output.read_text()
    assert text.index("Bacteria") < text.index("Eukaryota") < text.index("Virus")
    assert text.index("Animalia") < text.index("Fungi") < text.index("Plantae")


def test_cli_layer_size():
    assert invoke("layer-size", PRE_TREEDICT).output.strip() == "8"


def test_cli_prune(tmp_path):
    output = tmp_path / "pruned.st"
    invoke("prune", PRE_TREEDICT, 3, output)
    pruned = SeqTree.load(output)
    assert type(pruned) is SeqTree
    assert len(pruned) == 15
    assert path_str(pruned.node("NC_000913.3")) == "root/Bacteria/Proteobacteria"
    assert path_str(pruned.node("NC_000964.3")) == "root/Bacteria/Firmicutes"
    assert path_str(pruned.node("NC_000001.11")) == "root/Eukaryota/Animalia"
    assert path_str(pruned.node("NC_001416.1")) == "root/Virus/Caudovirales"
    assert pruned["NC_000964.3"].partition == 6
    assert pruned.classification_tree.render_equal("""
        root
        ├── Bacteria
        │   ├── Proteobacteria
        │   └── Firmicutes
        ├── Eukaryota
        │   ├── Plantae
        │   ├── Animalia
        │   └── Fungi
        └── Virus
            └── Caudovirales
    """)
    # The input file still loads unchanged
    assert_matches(SeqTree.load(PRE_TREEDICT), PRE_TREEDICT_EXPECTED, 8, PRE_TREEDICT_RENDER)


def test_cli_set_partition(tmp_path):
    output = tmp_path / "partitioned.st"
    invoke("set-partition", PRE_TREEDICT, "NC_00*", 9, output)
    seqtree = SeqTree.load(output)
    assert set(seqtree.accessions(partition=9)) == {
        accession for accession in PRE_TREEDICT_EXPECTED if accession.startswith("NC_00")
    }
    assert seqtree["NZ_CP009072.1"].partition == 0
    assert seqtree["NC_037304.1"].partition == 1


def test_cli_merge(tmp_path):
    other = SeqTree()
    archaea = SoftmaxNode("Archaea", parent=other.classification_tree)
    bacteria = SoftmaxNode("Bacteria", parent=other.classification_tree)
    proteo = SoftmaxNode("Proteobacteria", parent=bacteria)
    other.add("NC_000917.1", archaea, 8)
    other.add("NC_003197.2", proteo, 9)  # same node, new partition
    other_path = tmp_path / "other.st"
    other.save(other_path)

    output = tmp_path / "merged.st"
    invoke("merge", PRE_TREEDICT, other_path, output)
    merged = SeqTree.load(output)
    expected = dict(PRE_TREEDICT_EXPECTED)
    expected["NC_000917.1"] = (8, "root/Archaea")
    expected["NC_003197.2"] = (9, "root/Bacteria/Proteobacteria")
    assert len(merged) == len(expected)
    for accession, (partition, path) in expected.items():
        assert merged[accession].partition == partition
        assert path_str(merged.node(accession)) == path
    assert merged.classification_tree.layer_size == 9


def test_cli_sunburst(tmp_path):
    output = tmp_path / "x.html"
    invoke("sunburst", PRE_TREEDICT, "--output", output)
    html = output.read_text()
    assert "Gammaproteobacteria" in html
    assert "Caudovirales" in html


def test_cli_pickle_tree(tmp_path):
    import pickle

    output = tmp_path / "tree.pkl"
    invoke("pickle-tree", PRE_TREEDICT, output)
    with open(output, "rb") as f:
        tree = pickle.load(f)
    assert tree.render_equal(PRE_TREEDICT_RENDER)


@pytest.fixture
def fixture_seqbank(tmp_path):
    from seqbank import SeqBank

    path = tmp_path / "fixture.sb"
    seqbank = SeqBank(path, write=True, engine="lmdb")
    for i, accession in enumerate(PRE_TREEDICT_EXPECTED):
        if accession != "NC_045512.2":  # leave one out for intersection-seqbank
            seqbank.add("ACGT" * (10 + i), accession)
    seqbank.close()
    return path


def test_cli_export(fixture_seqbank, tmp_path):
    output = tmp_path / "export.fasta"
    invoke("export", PRE_TREEDICT, fixture_seqbank, output, "--partition", 2, "--length", 20, "--seed", 3)
    records = list(SeqIO.parse(output, "fasta"))
    assert {r.id for r in records} == {
        "NC_003197.2#Bacteria/Proteobacteria",
        "NC_001133.9#Eukaryota/Fungi",
        "NC_003070.9#Eukaryota/Plantae",
    }
    assert all(len(r.seq) == 20 for r in records)


def test_cli_intersection_seqbank(fixture_seqbank, tmp_path):
    output = tmp_path / "intersection.st"
    invoke("intersection-seqbank", PRE_TREEDICT, fixture_seqbank, output)
    seqtree = SeqTree.load(output)
    assert set(seqtree) == set(PRE_TREEDICT_EXPECTED) - {"NC_045512.2"}
    assert path_str(seqtree.node("NC_000964.3")) == "root/Bacteria/Firmicutes/Bacilli"
