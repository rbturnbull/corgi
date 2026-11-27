"""The Corgi application: training, prediction and tools built with torchapp."""

from typing import TYPE_CHECKING
from pathlib import Path
import typer
import torchapp as ta
from rich.console import Console

if TYPE_CHECKING:
    from torch import nn
    import pandas as pd
    from hierarchicalsoftmax.nodes import SoftmaxNode
    from torchmetrics import Metric
    from .data import CorgiDataModule

console = Console()


def limit_torch_threads(num_threads: int | None) -> None:
    """Limits the number of CPU threads that PyTorch uses.

    Args:
        num_threads (int | None): The maximum number of threads. If None, then the PyTorch default is left unchanged.

    Raises:
        typer.BadParameter: If `num_threads` is less than 1.
    """
    if num_threads is None:
        return

    if num_threads < 1:
        raise typer.BadParameter("num_threads must be at least 1.")

    import torch

    torch.set_num_threads(num_threads)


def output_results_bar_chart(predictions: "pd.Series", top_k: int = 10, bar_size: int = 80):
    """Prints a table with a bar chart of the proportion of each prediction.

    Args:
        predictions (pd.Series): The prediction for each sequence.
        top_k (int): The number of most common predictions to show. The rest are summed into 'Other Categories'.
            If zero, then all predictions are shown.
        bar_size (int): The number of characters in a bar which represents 100%.
    """
    from rich.table import Table
    from rich.box import SIMPLE

    value_counts = predictions.value_counts()
    total_categories = len(value_counts)
    if top_k:
        original_value_counts = value_counts
        value_counts = value_counts.iloc[:top_k]
    table = Table(box=SIMPLE)
    table.add_column("Prediction", justify="left", style="bold")
    table.add_column("Proportion", justify="left", style="blue")
    table.add_column("Count", justify="right")
    for prediction, count in value_counts.items():
        proportion = count / len(predictions)
        bar = "█" * int(proportion * bar_size)
        table.add_row(prediction, f"{bar} {proportion:.1%}", f"{count}")
    if total_categories > top_k:
        count = sum(original_value_counts.iloc[top_k:])
        proportion = count / len(predictions)
        bar = "█" * int(proportion * bar_size)
        table.add_row("Other Categories", f"{bar} {proportion:.1%}", f"{count}")
    # Add line
    table.add_row('────────────────────', '─' * bar_size, '─' * 10, style="red")
    table.add_row("Total", "", f"{len(predictions)}")

    console.print(table)


def set_alphas_with_phi(tree, phi=1.0):
    """Sets the `alpha` (loss weight) of each node in the tree to `phi` raised to the power of the node's depth.

    Args:
        tree (SoftmaxNode): The root of the classification tree.
        phi (float): The multiplication factor for the loss at each level of the tree.
    """
    import numpy as np

    for node in tree.pre_order_iter():
        node.alpha = np.power(phi, len(node.ancestors))


class Corgi(ta.TorchApp):
    """
    corgi - Classifier for ORganelle Genomes (Inter alia)
    """

    @ta.method
    def data(
        self,
        seqtree: Path = ta.Param(..., help="The seqtree which has the sequences to use."),
        seqbank: Path = ta.Param(..., help="The seqbank file with the sequences."),
        validation_partition: int = ta.Param(default=0, help="The partition to use for validation."),
        batch_size: int = ta.Param(default=32, help="The batch size."),
        validation_length: int = ta.Param(
            default=1_000, help="The standard length of sequences to use for validation."
        ),
        phi: float = ta.Param(
            default=1.0,
            tune=True,
            tune_min=0.8,
            tune_max=1.2,
            help="A multiplication factor for the loss at each level of the tree.",
        ),
        test_partition: int = ta.Param(
            default=-1, help="The partition to retain for testing (by default, -1 so that it is not used)."
        ),
        minimum_length: int = ta.Param(
            default=150, help="The minimum length to truncate sequences in a training batch."
        ),
        maximum_length: int = ta.Param(
            default=3_000, help="The maximum length to truncate sequences in a training batch."
        ),
        skewness: float = ta.Param(default=5, help="The skewness of the distribution of sequence lengths in a batch."),
        loc: float = ta.Param(
            default=600, help="A parameter to shift the centre of the distribution of sequence lengths."
        ),
        scale: float = ta.Param(default=1000, help="A parameter to scale the distribution of sequence lengths."),
        # tips_mode:bool = False,
        max_items: int = ta.Param(
            default=0, help="The maximum number of items to use for training. If zero then all items are used."
        ),
        train_all: bool = ta.Param(default=False, help="Whether or not to use the validation partition for training."),
    ) -> "CorgiDataModule":
        """
        Creates a Pytorch Lightning object which Corgi uses in training and prediction.
        """
        from seqbank import SeqBank
        from polytorch import HierarchicalData
        from .data import CorgiDataModule
        from .seqtree import SeqTree

        assert seqtree is not None, "No seqtree given"
        assert seqbank is not None, "No seqbank given"

        seqtree = Path(seqtree)
        seqbank = Path(seqbank)

        print(f"Loading seqtree {seqtree}")
        seqtree = SeqTree.load(seqtree)
        self.classification_tree = seqtree.classification_tree

        print(f"Loading seqbank {seqbank}")
        seqbank = SeqBank(seqbank)

        self.classification_tree = seqtree.classification_tree

        set_alphas_with_phi(self.classification_tree, phi=phi)

        self.output_types = [
            HierarchicalData(root=self.classification_tree),
        ]

        print(f"Creating dataloaders with batch_size {batch_size} and validation partition {validation_partition}.")
        data = CorgiDataModule(
            seqtree=seqtree,
            seqbank=seqbank,
            batch_size=batch_size,
            validation_partition=validation_partition,
            max_items=max_items,
            minimum_length=minimum_length,
            maximum_length=maximum_length,
            validation_length=validation_length,
            test_partition=test_partition,
            train_all=train_all,
            skewness=skewness,
            loc=loc,
            scale=scale,
        )

        return data

    @ta.method
    def module_class(self, **kwargs) -> 'CorgiLightningModule':
        """Returns the class of the Lightning module, which adds support for saving embeddings during prediction."""
        from .modules import CorgiLightningModule

        return CorgiLightningModule

    @ta.method("module_class", "checkpoint")
    def model(
        self,
        pretrained: Path = ta.Param(None, help="A pretrained model to finetune."),
        embedding_dim: int = ta.Param(
            default=8,
            help="The size of the embeddings for the nucleotides (N, A, G, C, T).",
            tune=True,
            tune_min=4,
            tune_max=32,
            log=True,
        ),
        cnn_layers: int = ta.Param(
            default=6,
            help="The number of 1D convolution layers.",
            tune=True,
            tune_min=2,
            tune_max=6,
        ),
        kernel_size_maxpool: int = ta.Param(
            default=2,
            help="The size of the pooling before going to the LSTM.",
        ),
        dropout: float = ta.Param(
            default=0.2,
            help="The amount of dropout to use. (not currently enabled)",
            tune=True,
            tune_min=0.0,
            tune_max=0.3,
        ),
        final_bias: bool = ta.Param(
            default=True,
            help="Whether or not to use bias in the final layer.",
            tune=True,
        ),
        kernel_size: int = ta.Param(
            default=3, help="The size of the kernels for CNN only classifier.", tune=True, tune_choices=[3, 5, 7, 9]
        ),
        cnn_dims_start: int = ta.Param(
            default=None,
            help="The size of the number of filters in the first CNN layer. If not set then it is derived from the MACC",
        ),
        factor: float = ta.Param(
            default=2.0,
            help="The factor to multiply the number of filters in the CNN layers each time it is downscaled.",
            tune=True,
            log=True,
            tune_min=0.5,
            tune_max=2.5,
        ),
        penultimate_dims: int = ta.Param(
            default=1024,
            help="The factor to multiply the number of filters in the CNN layers each time it is downscaled.",
            tune=True,
            log=True,
            tune_min=512,
            tune_max=2048,
        ),
        include_length: bool = True,
        transformer_heads: int = ta.Param(8, help="The number of heads in the transformer."),
        transformer_layers: int = ta.Param(
            0, help="The number of layers in the transformer. If zero then no transformer is used."
        ),
        macc: int = ta.Param(
            default=10_000_000,
            help="The approximate number of multiply or accumulate operations in the model. Used to set cnn_dims_start if not provided explicitly.",
        ),
        reload: bool = ta.Param(default=False, help="Whether or not to reload the pretrained model before using it."),
        **kwargs,
    ) -> 'nn.Module':
        """
        Creates a deep learning model for the Corgi to use.

        Returns:
            nn.Module: The created model.
        """
        from polytorch import total_size
        from .models import calc_cnn_dims_start, ConvClassifier

        assert self.classification_tree

        num_classes = total_size(self.output_types)

        if pretrained:
            if str(pretrained) == "default":
                pretrained = self.checkpoint(**kwargs)

            pretrained = self.process_location(pretrained, reload=reload)

            if not pretrained or not pretrained.is_file():
                raise FileNotFoundError(f"Cannot find pretrained model at '{pretrained}'")

            module_class = self.module_class(**kwargs)
            module = module_class.load_from_checkpoint(str(pretrained), weights_only=False)
            model = module.model
            if model.output_types_match(self.output_types):
                console.print(
                    f"[green]The output types of the pretrained model match the classification tree "
                    f"({num_classes} outputs). Keeping its final layer."
                )
                model.output_types = self.output_types
            else:
                old_outputs = model.final.out_features
                console.print(
                    f"[yellow]The output types of the pretrained model ({old_outputs} outputs) are different from "
                    f"the classification tree ({num_classes} outputs). Replacing its final layer with a new, "
                    f"randomly initialised one."
                )
                model.replace_output_types(self.output_types, final_bias=final_bias)
            return model

        # if cnn_dims_start not given then calculate it from the MACC
        if not cnn_dims_start:
            assert macc

            cnn_dims_start = calc_cnn_dims_start(
                macc=macc,
                seq_len=1024,  # arbitary number
                embedding_dim=embedding_dim,
                cnn_layers=cnn_layers,
                kernel_size=kernel_size,
                factor=factor,
                penultimate_dims=penultimate_dims,
                num_classes=num_classes,
            )

        return ConvClassifier(
            num_embeddings=5,  # i.e. the size of the vocab which is N, A, C, G, T
            kernel_size=kernel_size,
            factor=factor,
            cnn_layers=cnn_layers,
            output_types=self.output_types,
            kernel_size_maxpool=kernel_size_maxpool,
            final_bias=final_bias,
            dropout=dropout,
            cnn_dims_start=cnn_dims_start,
            penultimate_dims=penultimate_dims,
            include_length=include_length,
            transformer_layers=transformer_layers,
            transformer_heads=transformer_heads,
        )

    @ta.method
    def metrics(self) -> list[tuple[str, 'Metric']]:
        """Returns the metrics to track during validation, which are the accuracy at each rank of the taxonomic tree."""
        from hierarchicalsoftmax.metrics import RankAccuracyTorchMetric

        rank_accuracy = RankAccuracyTorchMetric(
            root=self.classification_tree,
            ranks={
                1: "type_accuracy",
                2: "superkingdom_accuracy",
                3: "kingdom_accuracy",
                4: "phylum_accuracy",
                5: "class_accuracy",
                6: "order_accuracy",
            },
        )

        return [('rank_accuracy', rank_accuracy)]

    @ta.method
    def monitor(self):
        """Returns the name of the metric to monitor when selecting the best checkpoint."""
        return "superkingdom_accuracy"

    @ta.method
    def loss_function(self):
        """Returns the loss function, which combines the losses for the hierarchical output of the model."""
        from polytorch import PolyLoss

        assert self.output_types
        return PolyLoss(data_types=self.output_types, feature_axis=1)

    def package_name(self) -> str:
        """
        Returns the name of the package.
        """
        return "bio-corgi"

    def find_input_paths(self, files: list[str], base_extensions: set[str] | None = None) -> list[Path]:
        """Finds the sequence files to classify.

        Directories are searched recursively for files with a recognised sequence file extension (optionally gzipped).

        Args:
            files (list[str]): Paths or URLs of files or directories.
            base_extensions (set[str] | None): The file extensions to accept. If not given, then the extensions for
                FASTA, GenBank, tabular and FASTQ files are used.

        Returns:
            list[Path]: The paths of the matching files.
        """
        base_extensions = base_extensions or {
            ".fa",
            ".fasta",
            ".fna",
            ".fas",
            ".frn",
            ".ref",  # FASTA
            ".genbank",
            ".gb",
            ".gbk",  # Genbank
            ".tab",
            ".tsv",  # Tabular
            ".fastq",
            ".fq",  # Fastq
        }

        # Function to check if a file matches allowed extensions (including .gz)
        def matches_extensions(file: Path):
            """Returns whether the file has one of the allowed extensions, with or without a '.gz' suffix."""
            return file.suffix in base_extensions or (
                file.suffix == ".gz" and any(file.stem.endswith(ext) for ext in base_extensions)
            )

        # Expand the list
        fasta_paths = []

        # If 'files' is a string or Path, convert it to a list
        if isinstance(files, (str, Path)):
            files = [files]

        for path in files:
            path = self.process_location(path)
            if path.is_dir():
                # If it's a directory, find all files with the specified extensions
                fasta_paths.extend([file for file in path.rglob("*") if matches_extensions(file)])
            else:
                # If it's not a directory, add the file to the list
                if matches_extensions(path):
                    fasta_paths.append(path)

        return fasta_paths

    def find_fasta_paths(self, files: list[str]) -> list[Path]:
        """Finds the FASTA files to classify.

        Args:
            files (list[str]): Paths or URLs of files or directories.

        Returns:
            list[Path]: The paths of the FASTA files.
        """
        return self.find_input_paths(files, base_extensions={".fa", ".fasta", ".fna", ".fas", ".frn", ".ref"})

    @ta.method
    def prediction_dataloader(
        self,
        module,
        input: list[str] = ta.Param(None, help="A FASTA file with sequences to be classified."),
        file: list[Path] = ta.Param(
            None, help="A FASTA file with sequences to be classified (DEPRECATED. Use `input`)."
        ),
        seqtree: Path = ta.Param(None, help="The seqtree with the classification tree to use. DEPRECATED."),
        embeddings: Path = ta.Param(None, help="A path to save the embeddings from the model output."),
        max_seqs: int = None,
        batch_size: int = 1,
        max_length: int = 5_000,
        min_length: int = 128,
        num_threads: int = ta.Param(
            default=None,
            help="The maximum number of PyTorch CPU threads to use during prediction. If not set, PyTorch uses its default.",
        ),
        **kwargs,
    ):
        """Creates the dataloader for the sequences to be classified.

        Long sequences are split into overlapping chunks. The details of the chunks are recorded as the dataloader is
        iterated so that the predictions can be combined for each sequence.

        Raises:
            typer.BadParameter: If no sequence files are found in the input.
        """
        from .data import SeqIODataloader
        from .seqtree import SeqTree

        limit_torch_threads(num_threads)

        files = []
        if input:
            files += self.find_input_paths(input)

        if file:
            files += self.find_input_paths(file)

        if not files:
            raise typer.BadParameter("No files given to classify.")

        if seqtree and Path(seqtree).exists():
            seqtree = SeqTree.load(seqtree)
            self.classification_tree = seqtree.classification_tree
        else:
            self.classification_tree = module.hparams['classification_tree']
        self.dataloader = SeqIODataloader(
            files=files, batch_size=batch_size, max_length=max_length, max_seqs=max_seqs, min_length=min_length
        )

        if embeddings:
            module.set_embedding_path(
                embeddings_path=embeddings,
                dataloader=self.dataloader,
            )
        return self.dataloader

    def node_to_str(self, node: 'SoftmaxNode') -> str:
        """
        Converts the node to a string
        """
        from .seqtree import node_to_str

        return node_to_str(node)

    @ta.method
    def output_results(
        self,
        results,
        output_csv: Path = ta.Param(default=None, help="A path to output the results as a CSV."),
        output_tips_csv: Path = ta.Param(
            default=None, help="A path to output the results as a CSV which only stores the probabilities at the tips."
        ),
        # output_fasta: Path = ta.Param(default=None, help="A path to output the results in FASTA format."),
        image_dir: Path = ta.Param(default=None, help="A directory to output the results as images."),
        image_format: str = "svg",
        image_threshold: float = 0.005,
        prediction_threshold: float = ta.Param(
            default=0.5, help="The threshold value for making hierarchical predictions."
        ),
        **kwargs,
    ):
        """Processes the model output into predictions and writes the requested outputs.

        The probabilities for the chunks of each sequence are averaged, a greedy hierarchical prediction is made, and a
        summary bar chart is printed. Optionally the results are written to CSV files and images of the probabilities
        are rendered for each sequence.
        """
        import torch
        import pandas as pd
        from hierarchicalsoftmax.inference import node_probabilities, greedy_predictions, render_probabilities

        assert self.classification_tree  # This should be saved on the checkpoint

        classification_probabilities = node_probabilities(results[0], root=self.classification_tree)

        if hasattr(self.classification_tree, "node_list_softmax"):
            category_names = [self.node_to_str(node) for node in self.classification_tree.node_list_softmax]
        else:
            # Backwards compatibility for older seqtree files which don't have the node_list_softmax attribute,
            # in which case we just use all non-root nodes as categories.
            category_names = [self.node_to_str(node) for node in self.classification_tree.node_list if not node.is_root]

        chunk_details = pd.DataFrame(
            self.dataloader.chunk_details, columns=["file", "original_id", "description", "chunk"]
        )
        predictions_df = pd.DataFrame(classification_probabilities.numpy(), columns=category_names)

        results_df = pd.concat(
            [chunk_details.drop(columns=['chunk']), predictions_df],
            axis=1,
        )

        # Average over chunks
        results_df["chunk_index"] = results_df.index
        results_df = results_df.groupby(["file", "original_id", "description"]).mean().reset_index()

        # sort to get original order
        results_df = results_df.sort_values(by="chunk_index").drop(columns=["chunk_index"])

        # Get new tensors now that we've averaged over chunks
        classification_probabilities = torch.as_tensor(results_df[category_names].to_numpy())

        # get greedy predictions which can use the raw activation or the softmax probabilities
        predictions = greedy_predictions(
            classification_probabilities,
            root=self.classification_tree,
            threshold=prediction_threshold,
        )

        results_df['prediction'] = [self.node_to_str(node) for node in predictions]

        results_df['accession'] = results_df['original_id'].apply(lambda x: x.split("#")[0])

        def get_prediction_probability(row):
            """Returns the probability of the predicted node in a row of results, or 1.0 if it is the root."""
            prediction = row["prediction"]
            if prediction in row:
                return row[prediction]
            return 1.0

        results_df['probability'] = results_df.apply(get_prediction_probability, axis=1)

        # Reorder columns
        results_df = results_df[
            ["file", "accession", "prediction", "probability", "original_id", "description"] + category_names
        ]

        # Output images
        if image_dir:
            console.print(f"Writing inference probability renders to: {image_dir}")
            image_dir = Path(image_dir)
            image_paths = []
            for _, row in results_df.iterrows():
                filepath = row['file']
                accession = row['accession']
                image_path = image_dir / Path(filepath).name / f"{accession}.{image_format}"
                image_paths.append(image_path)

            render_probabilities(
                root=self.classification_tree,
                filepaths=image_paths,
                probabilities=classification_probabilities,
                predictions=predictions,
                threshold=image_threshold,
            )

        # Output Bar Chart
        output_results_bar_chart(results_df["prediction"], top_k=10)

        if not (image_dir or output_csv or output_tips_csv):
            print("No output files requested.")

        # if output_fasta:
        #     console.print(f"Writing results for {len(results_df)} repeats to: {output_fasta}")
        #     with open(output_fasta, "w") as fasta_out:
        #         for file in self.dataloader.files:
        #             for record in SeqIO.parse(file, "fasta"):
        #                 original_id = record.id
        #                 row = results_df.loc[results_df.original_id == original_id]
        #                 if len(row) == 0:
        #                     SeqIO.write(record, fasta_out, "fasta")
        #                     continue

        #                 accession = row['accession'].item()
        #                 prediction = row["prediction"].item()

        #                 new_id = f"{accession}#{prediction}"
        #                 record.id = new_id

        #                 # Adapt description
        #                 record.description = record.description.replace(original_id, "")
        #                 last_bracket = record.description.rfind(")")
        #                 if last_bracket == -1:
        #                     record.description = f"{record.description} ( "
        #                 else:
        #                     record.description = record.description[:last_bracket].rstrip() + ", "

        #                 if prediction in row:
        #                     new_probability = row[prediction].values[0]
        #                 else:
        #                     new_probability = 1.0 # i.e.root
        #                 record.description = f"{record.description} classification probability = {new_probability:.2f} )"

        #                 SeqIO.write(record, fasta_out, "fasta")

        if output_tips_csv:
            output_tips_csv = Path(output_tips_csv)
            output_tips_csv.parent.mkdir(exist_ok=True, parents=True)
            non_tips = [self.node_to_str(node) for node in self.classification_tree.node_list if not node.is_leaf]
            tips_df = results_df.drop(columns=non_tips)
            tips_df.to_csv(output_tips_csv, index=False)

        if output_csv:
            output_csv = Path(output_csv)
            output_csv.parent.mkdir(exist_ok=True, parents=True)
            console.print(f"Writing results for {len(results_df)} sequences to: {output_csv}")
            results_df.to_csv(output_csv, index=False)

        # if self.vector:
        #     # x = results_df.to_xarray()
        #     # breakpoint()
        #     # embeddings = xr.DataArray(results[0][1], dims=("accession", "embedding"))
        #     # embeddings.to_netcdf("embeddings.nc")
        #     torch.save(results[0][1], "embeddings.pkl")

        return results_df

    @ta.method
    def extra_hyperparameters(self) -> dict:
        """Extra hyperparameters to save with the module."""
        return dict(
            classification_tree=self.classification_tree,
        )

    @ta.method
    def checkpoint(
        self,
        checkpoint: Path = ta.Param(
            default=None, help="A path to a checkpoint to load. If not given then a default checkpoint is used."
        ),
        large: bool = ta.Param(
            default=False, help="Whether or not to use a large checkpoint (overridden by `checkpoint` parameter)."
        ),
    ) -> str:
        """Returns the location of the checkpoint to use: the given path, or a default (small or large) pretrained model."""
        if checkpoint:
            return checkpoint
        if large:
            # return "https://figshare.unimelb.edu.au/ndownloader/files/55166705"
            return "https://ndownloader.figshare.com/files/55166705"
            raise NotImplementedError("Large checkpoint not yet available.")

        # return "https://figshare.unimelb.edu.au/ndownloader/files/55166714"
        return "https://ndownloader.figshare.com/files/55166714"

    @ta.tool
    def refseq_to_seqtree(
        self,
        output: Path = ta.Param(..., help="The path to save the SeqTree."),
        seqbank: Path = ta.Param(..., help="The SeqBank with the sequences for the RefSeq accessions."),
        seqbank_output: Path = ta.Param(
            default=None, help="Where to save a new SeqBank containing only the sequences selected for the SeqTree."
        ),
        engine: str = ta.Param(
            default="lmdb",
            help="The storage engine for the output SeqBank: 'lmdb', 'rocksdict' or 'speedict'. "
            "'rocksdict' requires installing bio-corgi[rocksdict] and 'speedict' requires seqbank[speedict].",
        ),
        render: Path = ta.Param(default=None, help="The path to render an image of the SeqTree."),
        accessions: Path = ta.Param(default=None, help="The path to write a list of the accessions in the SeqTree."),
        partitions: int = ta.Param(default=6, help="The number of cross-validation partitions."),
        max_seqs: int = ta.Param(
            default=100, help="The maximum number of sequences for each leaf node. Use 0 for no limit."
        ),
        catalog: Path = ta.Param(
            default=None, help="The path to a RefSeq catalog. If not given, then the latest release is downloaded."
        ),
        ranks: str = ta.Param(
            default="superkingdom,kingdom,phylum,class,order",
            help="The comma-separated taxonomic ranks to include in the tree.",
        ),
        restrict_ranks: str = ta.Param(
            default="class,order", help="The comma-separated ranks of the nodes which sequences can be assigned to."
        ),
        mitochondrion_ranks: str = ta.Param(default="", help="Overrides `ranks` for mitochondrion sequences."),
        plastid_ranks: str = ta.Param(default="", help="Overrides `ranks` for plastid sequences."),
        plasmid_ranks: str = ta.Param(default="", help="Overrides `ranks` for plasmid sequences."),
        nuclear_ranks: str = ta.Param(default="", help="Overrides `ranks` for nuclear sequences."),
        mitochondrion_restrict_ranks: str = ta.Param(
            default="", help="Overrides `restrict_ranks` for mitochondrion sequences."
        ),
        plastid_restrict_ranks: str = ta.Param(default="", help="Overrides `restrict_ranks` for plastid sequences."),
        plasmid_restrict_ranks: str = ta.Param(default="", help="Overrides `restrict_ranks` for plasmid sequences."),
        nuclear_restrict_ranks: str = ta.Param(default="", help="Overrides `restrict_ranks` for nuclear sequences."),
        print_tree: bool = ta.Param(default=False, help="Whether or not to print the tree to the screen."),
    ):
        """
        Builds a SeqTree from the RefSeq catalog for the accessions found in a SeqBank.

        Each accession is placed in the taxonomic tree and assigned to a cross-validation partition.
        """
        from .refseq import refseq_to_seqtree

        return refseq_to_seqtree(
            output=output,
            seqbank=seqbank,
            seqbank_output=seqbank_output,
            engine=engine,
            render=render,
            accessions=accessions,
            partitions=partitions,
            max_seqs=max_seqs,
            catalog=catalog,
            ranks=ranks,
            restrict_ranks=restrict_ranks,
            mitochondrion_ranks=mitochondrion_ranks,
            plastid_ranks=plastid_ranks,
            plasmid_ranks=plasmid_ranks,
            nuclear_ranks=nuclear_ranks,
            mitochondrion_restrict_ranks=mitochondrion_restrict_ranks,
            plastid_restrict_ranks=plastid_restrict_ranks,
            plasmid_restrict_ranks=plasmid_restrict_ranks,
            nuclear_restrict_ranks=nuclear_restrict_ranks,
            print_tree=print_tree,
        )
