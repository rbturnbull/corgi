"""SeqTree: a mapping from sequence accessions to partitions and nodes in a classification tree."""

from typing import TYPE_CHECKING, List, Optional
from pathlib import Path
import hashlib
import typer
from rich.progress import track
from hierarchicalsoftmax.treedict import TreeDict, NodeDetail, AlreadyExists  # noqa: F401  AlreadyExists is re-exported

if TYPE_CHECKING:
    from hierarchicalsoftmax import SoftmaxNode
    from seqbank import SeqBank


def str_to_int_hash(s: str) -> int:
    """Return a deterministic 32-bit integer seed from the string's MD5 hash."""
    hash_object = hashlib.md5(s.encode())
    hash_digest = hash_object.digest()

    # Convert the hash to an integer
    seed_number = int.from_bytes(hash_digest, 'big')
    seed_number = seed_number % (2**32)  # The maximum value is 2**32-1 for a numpy seed

    return seed_number


def node_to_str(node: "SoftmaxNode") -> str:
    """
    Converts the node to a string
    """
    # return "/".join([str(n) for n in node.ancestors[1:]] + [str(node)])
    result = str(node)
    ancestors = node.ancestors[1:]
    if ancestors:
        result = f"{ancestors[0]}/{result}"
    return result


# Alias, not a subclass: pickles saved before SeqTree subclassed TreeDict reference
# `corgi.seqtree.SeqDetail`, and `NodeDetail` has the same `(partition, node_id)` state.
SeqDetail = NodeDetail


class SeqTree(TreeDict):
    """A TreeDict from sequence accessions to their partition and node in a classification tree.

    Keeps corgi's accession-based method names and adds SeqBank-specific methods.
    """

    def accessions(self, partition: int | None = None):
        """Return all accession keys or an iterator over the requested partition."""
        return self.keys(partition)

    def accessions_in_partition(self, partition: int):
        """Yield accessions assigned to the given partition."""
        return self.keys_in_partition(partition)

    def accessions_to_file(self, file: Path) -> None:
        """Writes all the accessions of this SeqTree to a file."""
        return self.keys_to_file(file)

    def prune(self, max_depth: int) -> "SeqTree":
        """
        Returns a new SeqTree with the classification tree truncated to a maximum depth.

        The original SeqTree is not modified, although its tree is indexed (and so becomes read-only).
        """
        return self.truncate(max_depth)

    def export(
        self,
        seqbank: "SeqBank",
        output: Path | str,
        length: int = 0,
        format: str = "",
        seed: int = 0,
        partition: int | None = None,
    ):
        """
        Outputs sequences from a seqbank into a file.

        If the partition is given then only the accessions in the partition are exported.
        The format of the exported file. If not given, then it will be inferred from the file extension of the output.

        The slice is taken from a random position in the sequence that is at least `length` long.

        Random seed can be set with `seed`.
        """
        import numpy as np
        from Bio.Seq import Seq
        from Bio import SeqIO
        from Bio.SeqRecord import SeqRecord
        from seqbank.transform import bytes_to_str
        from seqbank.io import get_file_format

        format = format or get_file_format(output)
        with open(output, "w") as f:
            for accession, detail in track(self.items()):
                if partition is not None and detail.partition != partition:
                    continue

                data = seqbank[accession]
                node = self.node(accession)
                # If the sequence is long enough, take a random slice
                if length and len(data) > length:
                    start_max = len(data) - length
                    my_seed = seed + str_to_int_hash(accession)
                    np.random.seed(my_seed % 2**32)
                    start = np.random.randint(0, start_max + 1)
                    data = data[start : start + length]

                seq_string = bytes_to_str(data)
                node_str = node_to_str(node)
                record = SeqRecord(
                    Seq(seq_string),
                    id=f"{accession}#{node_str}",
                    description="",
                )

                SeqIO.write(record, f, format)

    def intersection_seqbank(self, seqbank: "SeqBank") -> List[str]:
        """
        Removes any accession that is not found in a SeqBank.

        Returns a list of missing accessions.
        """
        my_accessions = self.keys()
        missing = seqbank.missing(my_accessions)
        for accession in missing:
            del self[accession]
        return missing


app = typer.Typer()


@app.command()
def intersection_seqbank(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    seqbank: Path = typer.Argument(..., help="The path to the SeqBank."),
    output: Path = typer.Argument(..., help="The path to the SeqBank."),
):
    """
    Takes a SeqTree and removes any accession that is not found in a SeqBank.

    Saves the output SeqTree to `output`.
    """
    from seqbank import SeqBank

    seqtree = SeqTree.load(seqtree)
    seqbank = SeqBank(seqbank)
    try:
        seqtree.intersection_seqbank(seqbank)
    finally:
        seqbank.close()
    seqtree.save(output)


@app.command()
def accessions(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    partition: Optional[int] = typer.Option(None, help="The index of the partition to list."),
):
    """
    Prints a list of accessions in a SeqTree.

    If a partition is given, then only the accessions for that partition are given.
    """
    seqtree = SeqTree.load(seqtree)
    for accession in seqtree.accessions(partition=partition):
        print(accession)


@app.command()
def export(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    seqbank: Path = typer.Argument(..., help="The path to the SeqBank."),
    output: Path = typer.Argument(..., help="The path to the output file."),
    length: int = typer.Option(None, help="If used then a subsequence this maximum length is selected."),
    seed: int = typer.Option(42, help="The random seed to use when slicing the length."),
    partition: Optional[int] = typer.Option(
        None,
        help="The index of the partition to include in the export. If not given then all accesions will be exported.",
    ),
    format: str = typer.Option(
        "",
        help="The format of the exported file. If not given, then it will be inferred from the file extension of the output.",
    ),
):
    """Export sequences with accession and classification labels from a SeqBank.

    Optionally select a partition and pass length and seed options to the
    exporter. Infer the sequence format from the output path if omitted.
    """
    from seqbank import SeqBank

    seqtree = SeqTree.load(seqtree)
    seqbank = SeqBank(seqbank)
    try:
        seqtree.export(seqbank, output, format=format, length=length, seed=seed, partition=partition)
    finally:
        seqbank.close()


@app.command()
def render(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    output: Optional[Path] = typer.Option(None, help="The path to save the rendered tree."),
    print: bool = typer.Option(True, help="Whether or not to print the tree to the screen."),
    count: bool = typer.Option(False, help="Whether or not to print the count of accessions at each node."),
    partition_counts: bool = typer.Option(
        False, help="Whether or not to print the count of each partition at each node."
    ),
    alphabetical: bool = typer.Option(False, help="Whether or not to sort the children of each node alphabetically."),
):
    """Render a saved SeqTree, optionally displaying or saving accession counts."""
    seqtree = SeqTree.load(seqtree)
    seqtree.render(
        filepath=output, print=print, count=count, partition_counts=partition_counts, alphabetical=alphabetical
    )


@app.command()
def count(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
):
    """Print the number of accessions in a saved SeqTree."""
    seqtree = SeqTree.load(seqtree)
    print(len(seqtree))


@app.command()
def sunburst(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    show: bool = typer.Option(False, help="Whether or not to show the plot."),
    output: Path = typer.Option(None, help="The path to save the rendered tree."),
    width: int = typer.Option(1000, help="The width of the plot."),
    height: int = typer.Option(0, help="The height of the plot. If 0 then it will be calculated based on the width."),
):
    """Plot accession counts as a sunburst and optionally display or save it.

    Save HTML for an .html output path and an image otherwise. Default the
    plot height to its width when height is zero.
    """
    seqtree = SeqTree.load(seqtree)
    height = height or width

    fig = seqtree.sunburst(width=width, height=height)
    if show:
        fig.show()

    if output:
        output = Path(output)
        output.parent.mkdir(exist_ok=True, parents=True)

        if output.suffix.lower() == ".html":
            fig.write_html(output)
        else:
            # https://github.com/plotly/plotly.py/issues/3469
            import plotly.io as pio

            try:  # Kaleido 0.x only
                pio.kaleido.scope.mathjax = None
            except AttributeError:
                pass
            fig.write_image(output)


@app.command()
def prune(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    max_depth: int = typer.Argument(..., help="The maximum depth to prune the tree."),
    output: Path = typer.Argument(..., help="The path to the output file."),
):
    """
    Prunes the tree to a maximum depth.
    """
    seqtree = SeqTree.load(seqtree)
    new_tree = seqtree.prune(max_depth)
    new_tree.save(output)


@app.command()
def layer_size(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
):
    """
    Prints the size of the neural network layer to predict the classification tree.
    """
    seqtree = SeqTree.load(seqtree)
    print(seqtree.classification_tree.layer_size)


@app.command()
def pickle_tree(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    output: Path = typer.Argument(..., help="The path to the output pickle file."),
):
    """Extract the classification tree from a saved SeqTree into a pickle file."""
    seqtree = SeqTree.load(seqtree)
    seqtree.pickle_tree(output)


@app.command()
def set_partition(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    pattern: str = typer.Argument(..., help="The pattern to match accessions."),
    partition: int = typer.Argument(..., help="The partition to set for matching accessions."),
    output: Path = typer.Argument(..., help="The path to the output file."),
):
    """Set the partition for accessions matching a shell-style pattern and save."""
    seqtree = SeqTree.load(seqtree)
    seqtree.set_partition(pattern, partition)
    seqtree.save(output)


@app.command()
def merge(
    seqtree: Path = typer.Argument(..., help="The path to the SeqTree."),
    other: Path = typer.Argument(..., help="The path to the other SeqTree."),
    output: Path = typer.Argument(..., help="The path to the output file."),
):
    """Merge another SeqTree into this one and save."""
    seqtree = SeqTree.load(seqtree)
    other = SeqTree.load(other)
    seqtree.merge(other)
    seqtree.save(output)


if __name__ == "__main__":
    app()
