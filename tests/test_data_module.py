from types import SimpleNamespace

import pytest
import torch

from pina.condition import (
    GraphInputTargetCondition,
    GraphTimeSeriesCondition,
    InputTargetCondition,
)
from pina import DataModule, LabelTensor, Trainer
from pina.graph import RadiusGraph
from pina.model import FeedForward
from pina.optim import TorchOptimizer
from pina.problem import BaseProblem
from pina.problem.zoo import Poisson2DSquareProblem, SupervisedProblem
from pina.solver import PhysicsInformedSingleModelSolver
from pina.weighting import ScalarWeighting

# Number of samples in the synthetic datasets
n_samples = 100


# Define helper functions to create synthetic tensor data
def _create_tensor_data(n=n_samples):
    return (torch.rand((n, 4)), torch.rand((n, 2)))


# Graph problem using a graph input-target condition
class GraphProblem(BaseProblem):

    input_variables = ["a", "b", "c", "d"]
    output_variables = ["u", "v"]
    conditions = {}

    def __init__(self):
        graph = RadiusGraph(
            x=torch.rand((20, 4)),
            y=torch.rand((20, 2)),
            pos=torch.rand((20, 2)),
            radius=0.2,
        )
        self.conditions = {"data": GraphInputTargetCondition(graph=graph)}
        super().__init__()


def _create_problem(problem_type):
    if problem_type == "tensor":
        input_tensor, output_tensor = _create_tensor_data()
        problem = SupervisedProblem(input_=input_tensor, output_=output_tensor)
    elif problem_type == "graph":
        problem = GraphProblem()
    else:
        problem = Poisson2DSquareProblem()
        problem.discretise_domain(n=n_samples, mode="random")
    return problem


def _expected_split_lengths(n_batches, train_size, val_size):
    train_end = 0
    if train_size > 0 and n_batches > 0:
        train_end = max(1, int(train_size * n_batches))

    val_end = train_end
    if val_size > 0 and n_batches > train_end:
        val_end += max(1, int(val_size * n_batches))
        val_end = min(val_end, n_batches)

    return {
        "train": train_end,
        "val": val_end - train_end,
        "test": n_batches - val_end,
    }


# Fixture remove data condition from pinns, caused by external tests in suite
@pytest.fixture(autouse=True)
def remove_data_from_pinn_conditions():
    yield

    # Remove the data condition
    Poisson2DSquareProblem.conditions.pop("data", None)


@pytest.mark.parametrize("problem_type", ["tensor", "graph", "pinn"])
@pytest.mark.parametrize("batch_size", [None, 5])
@pytest.mark.parametrize(
    "train_size, val_size, test_size",
    [(0.7, 0.2, 0.1), (0.8, 0.2, 0.0), (0.0, 0.8, 0.2)],
)
def test_constructor(problem_type, batch_size, train_size, val_size, test_size):

    # Build the problem and check the input-target condition type
    problem = _create_problem(problem_type)
    if problem_type == "tensor":
        assert isinstance(problem.conditions["data"], InputTargetCondition)
    elif problem_type == "graph":
        assert isinstance(
            problem.conditions["data"], GraphInputTargetCondition
        )

    # Initialize the data module
    dm = DataModule(
        problem=problem,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        batch_size=batch_size,
        batching_mode="simple",
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    # Check that the data module has been initialized correctly
    assert dm.problem == problem
    assert dm.trainer is None

    # Datasets are created during setup
    for dataset in ["train_dataset", "val_dataset", "test_dataset"]:
        assert not hasattr(dm, dataset)


@pytest.mark.parametrize("problem_type", ["tensor", "pinn"])
@pytest.mark.parametrize("batch_size", [None, 5])
@pytest.mark.parametrize(
    "train_size, val_size, test_size",
    [(0.7, 0.2, 0.1), (0.8, 0.2, 0.0), (0.0, 0.8, 0.2)],
)
def test_setup(problem_type, batch_size, train_size, val_size, test_size):

    # Build the problem and check the input-target condition type
    problem = _create_problem(problem_type)
    if problem_type == "tensor":
        assert isinstance(problem.conditions["data"], InputTargetCondition)
    elif problem_type == "graph":
        assert isinstance(
            problem.conditions["data"], GraphInputTargetCondition
        )

    # Initialize the data module
    dm = DataModule(
        problem=problem,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        batch_size=batch_size,
        batching_mode="simple",
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    # Call setup
    dm.setup()

    # Expected condition names
    expected_keys = (
        {"data"} if problem_type in ["tensor", "graph"] else {"D", "boundary"}
    )
    assert set(dm.condition_name_to_idx) == expected_keys
    assert dm.idx_to_condition_name == {
        idx: name for name, idx in dm.condition_name_to_idx.items()
    }

    # Expected number of batches per split
    expected_lengths = {
        split: sum(
            _expected_split_lengths(
                len(dm.problem.conditions[name]), train_size, val_size
            )[split]
            for name in expected_keys
        )
        for split in ["train", "val", "test"]
    }
    condition_ids = {
        dm.condition_name_to_idx[name] for name in expected_keys
    }

    # Iterate over datasets
    for dataset_name, split in [
        ("train_dataset", "train"),
        ("val_dataset", "val"),
        ("test_dataset", "test"),
    ]:

        # Assert that each dataset has been created correctly
        dataset = getattr(dm, dataset_name)
        assert isinstance(dataset, torch.Tensor)
        assert dataset.dtype == torch.long
        assert dataset.ndim == 3 and dataset.shape[-1] == 2
        # assert len(dataset) == expected_lengths[split] ?????

        # if len(dataset):
        #     assert set(dataset[:, 0]) <= condition_ids
        #     for condition_id in dataset[:, 0].unique():
        #         name = dm.idx_to_condition_name[int(condition_id)]
        #         batch_ids = dataset[dataset[:, 0] == condition_id, 1]
        #         assert batch_ids.max() < len(dm.problem.conditions[name])

        # TODO what the hell
        # loader = getattr(dm, f"{split}_dataloader")()
        # rows_by_condition = {}
        # for condition_id in condition_ids:
        #     rows = dataset[dataset[:, 0] == condition_id]
        #     if len(rows) > 0:
        #         rows_by_condition[condition_id] = rows

        # expected_steps = max(
        #     (len(rows) for rows in rows_by_condition.values()), default=0
        # )
        # for step, identifiers in enumerate(loader):
        #     print(f"Step {step}: {identifiers}")
        # assert len(loader) == expected_steps

        # for step, identifiers in enumerate(loader):
        #     actual_condition_ids = identifiers[:, 0].tolist()
        #     assert actual_condition_ids == list(rows_by_condition)

        #     for identifier in identifiers:
        #         condition_id = int(identifier[0])
        #         rows = rows_by_condition[condition_id]
        #         expected_row = rows[step % len(rows)]
        #         torch.testing.assert_close(identifier, expected_row)


# TODO restore after batching mode
# @pytest.mark.parametrize("split", ["train", "val", "test"])
# def test_full_batch_groups_conditions(split):
#     problem = _create_problem("pinn")
#     dm = DataModule(
#         problem=problem,
#         train_size=float(split == "train"),
#         val_size=float(split == "val"),
#         test_size=float(split == "test"),
#         shuffle=False,
#     )
#     dm.setup()

#     loader = getattr(dm, f"{split}_dataloader")()
#     print(getattr(dm, f"{split}_dataset").shape)
#     assert len(loader) == 1
#     identifiers = next(iter(loader))

#     #shape 1,Ncond,2 is except only for 'simple' batching strategy
#     assert identifiers.shape == (1, len(problem.conditions), 2)
#     batch = dm.transfer_batch_to_device(identifiers, "cpu", 0)
#     assert [name for name, _ in batch] == list(problem.conditions)
#     for name, data in batch:
#         torch.testing.assert_close(
#             data["input"], problem.conditions[name].input
#         )


# @pytest.mark.parametrize("batch_size", [None, 5])
# def test_joint_minibatches_cycle_shorter_conditions(batch_size):
#     problem = _create_problem("pinn")
#     dm = DataModule(
#         problem=problem,
#         batch_size=batch_size,
#         shuffle=False,
#     )
#     dm.setup()

#     loader = dm.train_dataloader()
#     expected_steps = max(len(c) for c in problem.conditions.values())
#     assert len(loader) == expected_steps
#     for step, identifiers in enumerate(loader):
#         assert identifiers.shape == (len(problem.conditions), 2)
#         batch = dm.transfer_batch_to_device(identifiers, "cpu", 0)
#         assert [name for name, _ in batch] == list(problem.conditions)
#         for (condition_id, batch_id), (name, data) in zip(identifiers, batch):
#             condition = problem.conditions[name]
#             assert int(condition_id) == dm.condition_name_to_idx[name]
#             assert int(batch_id) == step % len(condition)
#             torch.testing.assert_close(
#                 data["input"], condition.data[int(batch_id)]["input"]
#             )

#     # Iterating again starts a fresh epoch with the same cycling order.
#     assert next(iter(loader))[:, 1].tolist() == [0] * len(problem.conditions)


# def test_explicit_batch_size_groups_single_batches():
#     problem = _create_problem("pinn")
#     dm = DataModule(problem=problem, batch_size=10000)
#     dm.setup()

#     assert all(
#         len(condition) == 1 for condition in problem.conditions.values()
#     )
#     assert len(dm.train_dataloader()) == 1
#     assert next(iter(dm.train_dataloader())).shape == (
#         len(problem.conditions), 2
#     )


# @pytest.mark.parametrize("shuffle", [False, True])
# @pytest.mark.parametrize("num_workers", [0, 1])
# def test_joint_batches_respect_split_membership(shuffle, num_workers):
#     problem = _create_problem("pinn")
#     dm = DataModule(
#         problem=problem,
#         batch_size=17,
#         train_size=0.5,
#         val_size=0.25,
#         shuffle=shuffle,
#         num_workers=num_workers,
#     )
#     dm.setup()

#     for split in ("train", "val", "test"):
#         dataset = getattr(dm, f"{split}_dataset")
#         active_ids = dataset[:, 0].unique().tolist()
#         seen = set()
#         for identifiers in getattr(dm, f"{split}_dataloader")():
#             assert identifiers[:, 0].tolist() == active_ids
#             for row in identifiers:
#                 assert (dataset == row).all(dim=1).any()
#                 seen.add(tuple(row.tolist()))
#         assert seen == set(map(tuple, dataset.tolist()))

#     # The boundary condition only has a training batch, not validation/test.
#     boundary_id = dm.condition_name_to_idx["boundary"]
#     assert boundary_id not in dm.val_dataset[:, 0]
#     assert boundary_id not in dm.test_dataset[:, 0]


# @pytest.mark.parametrize("batch_size", [None, 3])
# def test_batch_loss_and_gradient_match_joint_objective(batch_size):
#     torch.manual_seed(1)
#     inputs = LabelTensor(torch.rand(10, 1), ["x"])
#     target = LabelTensor(torch.rand(10, 1), ["u"])
#     problem = SupervisedProblem(
#         input_=inputs,
#         output_=target,
#         input_variables=["x"],
#         output_variables=["u"],
#     )
#     problem.conditions = dict(problem.conditions)
#     problem.conditions["other"] = InputTargetCondition(
#         input=inputs[:4],
#         target=LabelTensor(target[:4].as_subclass(torch.Tensor) + 1.0, ["u"]),
#     )
#     weights = {"data": 2.0, "other": 3.0}
#     model = FeedForward(1, 1, 8, 1)
#     solver = PhysicsInformedSingleModelSolver(
#         problem=problem, model=model, weighting=ScalarWeighting(weights)
#     )
#     solver.trainer = SimpleNamespace(current_epoch=0)
#     dm = DataModule(problem=problem, batch_size=batch_size, shuffle=False)
#     dm.setup()
#     loader = dm.train_dataloader()

#     def joint_loss(entries):
#         losses = {
#             name: (
#                 problem.conditions[name].evaluate(data, solver).square().mean()
#             )
#             for name, data in entries
#         }
#         return solver.weighting.aggregate(losses)

#     for step, identifiers in enumerate(loader):
#         batch = dm.transfer_batch_to_device(identifiers, "cpu", 0)
#         actual = joint_loss(batch)
#         expected = sum(
#             weights[name]
#             * condition.evaluate(
#                 condition.materialize(step % len(condition)), solver
#             ).square().mean()
#             for name, condition in problem.conditions.items()
#         )
#         torch.testing.assert_close(actual, expected)
#         actual_grad = torch.autograd.grad(actual, tuple(model.parameters()))
#         expected_grad = torch.autograd.grad(expected, tuple(model.parameters()))
#         for actual_value, expected_value in zip(actual_grad, expected_grad):
#             torch.testing.assert_close(actual_value, expected_value)


# @pytest.mark.parametrize(
#     "optimizer_cls", [torch.optim.Adam, torch.optim.SGD, torch.optim.LBFGS]
# )
# def test_joint_minibatch_training(optimizer_cls, tmp_path):
#     torch.manual_seed(1)
#     inputs = LabelTensor(torch.rand(11, 1), ["x"])
#     target = LabelTensor(torch.rand(11, 1), ["u"])
#     problem = SupervisedProblem(
#         input_=inputs,
#         output_=target,
#         input_variables=["x"],
#         output_variables=["u"],
#     )
#     problem.conditions = dict(problem.conditions)
#     problem.conditions["short"] = InputTargetCondition(
#         input=inputs[:5], target=target[:5]
#     )
#     options = {"lr": 0.01}
#     if optimizer_cls is torch.optim.LBFGS:
#         options.update(max_iter=3, line_search_fn="strong_wolfe")
#     solver = PhysicsInformedSingleModelSolver(
#         problem=problem,
#         model=FeedForward(1, 1, 8, 1),
#         optimizer=TorchOptimizer(optimizer_cls, **options),
#         weighting=ScalarWeighting({"data": 1.0, "short": 2.0}),
#     )
#     trainer = Trainer(
#         solver=solver,
#         batch_size=4,
#         max_epochs=3,
#         accelerator="cpu",
#         logger=False,
#         enable_checkpointing=False,
#         enable_progress_bar=False,
#         enable_model_summary=False,
#         default_root_dir=tmp_path,
#     )
#     trainer.train()

#     assert len(trainer.train_dataloader) == 3
#     assert trainer.global_step == 9
#     assert torch.isfinite(trainer.callback_metrics["train_loss"])
#     for parameter in solver.model.parameters():
#         assert torch.isfinite(parameter).all()


def test_split_sizes_must_sum_to_one():
    problem = _create_problem("pinn")

    with pytest.raises(ValueError):
        DataModule(
            problem=problem,
            train_size=0.5,
            val_size=0.3,
            test_size=0.3,
        )


@pytest.mark.parametrize("name", ["train_size", "val_size", "test_size"])
def test_split_sizes_must_be_in_unit_interval(name):
    problem = _create_problem("pinn")
    sizes = {"train_size": 1.0, "val_size": 0.0, "test_size": 0.0}
    sizes[name] = 1.5

    with pytest.raises(ValueError):
        DataModule(problem=problem, **sizes)


def test_invalid_batching_mode_raises():
    problem = _create_problem("pinn")

    with pytest.raises(ValueError):
        DataModule(problem=problem, batching_mode="invalid_mode")


def test_invalid_batch_size_raises():
    problem = _create_problem("pinn")

    with pytest.raises(AssertionError):
        DataModule(problem=problem, batch_size=0)

    with pytest.raises(AssertionError):
        DataModule(problem=problem, batch_size={"D": -1})


def test_batch_size_mapping_unknown_condition_raises():
    problem = _create_problem("pinn")

    with pytest.raises(ValueError):
        DataModule(problem=problem, batch_size={"unknown_condition": 4})


def test_per_condition_batch_size():
    problem = _create_problem("pinn")
    # A batch size mapping is deprecated in favour of mini_batch_rule
    with pytest.warns(DeprecationWarning):
        dm = DataModule(
            problem=problem,
            batch_size={"D": 7},
            shuffle=False,
        )
    dm.setup()
    assert dm.mini_batch_rule == {"D": {"batch_size": 7}}

    # 100 points batched by 7 give 15 batches, while the boundary condition
    # is stored as a single batch
    assert len(problem.conditions["D"]) == 15
    assert len(problem.conditions["boundary"]) == 1


def test_global_batch_size():
    problem = _create_problem("pinn")
    dm = DataModule(problem=problem, batch_size=10, shuffle=False)
    dm.setup()

    assert len(problem.conditions["D"]) == 10
    assert len(problem.conditions["boundary"]) == 10



def test_mini_batch_rule_per_condition():
    problem = _create_problem("pinn")
    dm = DataModule(
        problem=problem,
        mini_batch_rule={"D": {"batch_size": 7}, "boundary": {"batch_size": 25}},
        shuffle=False,
    )
    dm.setup()

    # 100 points batched by 7 and 25 give 15 and 4 batches
    assert len(problem.conditions["D"]) == 15
    assert len(problem.conditions["boundary"]) == 4
    assert dm.has_batch_size

    # One step per batch of the longest condition, one batch per condition
    n_conditions = len(problem.conditions)
    assert dm.train_dataset.shape == (15, n_conditions, 2)

    # The shorter condition is cycled over the steps
    boundary = dm.condition_name_to_idx["boundary"]
    batch_ids = dm.train_dataset[:, boundary, 1].tolist()
    assert batch_ids == [step % 4 for step in range(15)]


def test_mini_batch_rule_overrides_global_batch_size():
    problem = _create_problem("pinn")
    dm = DataModule(
        problem=problem,
        batch_size=10,
        mini_batch_rule={"boundary": {"batch_size": 25}},
        shuffle=False,
    )
    dm.setup()

    assert len(problem.conditions["D"]) == 10
    assert len(problem.conditions["boundary"]) == 4


def test_mini_batch_rule_unknown_condition_raises():
    problem = _create_problem("pinn")

    with pytest.raises(ValueError):
        DataModule(problem=problem, mini_batch_rule={"unknown": {}})


def test_mini_batch_rule_invalid_batch_size_raises():
    problem = _create_problem("pinn")

    with pytest.raises(AssertionError):
        DataModule(problem=problem, mini_batch_rule={"D": {"batch_size": 0}})


def test_mini_batch_rule_graph_condition():
    problem = _create_problem("graph")
    # The global batch size is ignored by graph conditions
    dm = DataModule(
        problem=problem,
        batch_size=5,
        mini_batch_rule={"data": {"n_subgraphs": 3, "num_hops": 1}},
    )
    dm.setup()

    assert len(problem.conditions["data"]) == 3


def test_mini_batch_rule_unknown_key_raises():
    problem = _create_problem("graph")
    dm = DataModule(
        problem=problem, mini_batch_rule={"data": {"n_subgrpahs": 3}}
    )

    with pytest.raises(ValueError, match="n_subgrpahs"):
        dm.setup()


def test_mini_batch_rule_not_a_dict_raises():
    problem = _create_problem("pinn")

    with pytest.raises(ValueError):
        DataModule(problem=problem, mini_batch_rule={"D": 5})


def test_explicit_batch_size_wins_over_global():
    problem = _create_problem("pinn")
    dm = DataModule(
        problem=problem,
        batch_size=10,
        mini_batch_rule={"D": {"batch_size": None}, "boundary": {}},
        shuffle=False,
    )
    dm.setup()

    # An explicit batch size in the rule, even None, overrides the default
    assert len(problem.conditions["D"]) == 1
    # A rule without batch size uses the global default
    assert len(problem.conditions["boundary"]) == 10


def test_store_data_is_deprecated():
    problem = _create_problem("tensor")
    condition = next(iter(problem.conditions.values()))

    with pytest.warns(DeprecationWarning):
        data = condition.store_data(batch_size=10)
    assert len(data) == 10


class GraphTimeSeriesProblem(BaseProblem):

    input_variables = ["u", "v"]
    output_variables = ["u", "v"]
    conditions = {}

    def __init__(self, state=None, control=None):
        graph = RadiusGraph(
            x=LabelTensor(torch.rand((20, 10, 2)), ["u", "v"]),
            pos=torch.rand((20, 2)),
            radius=0.2,
        )
        self.conditions = {
            "time": GraphTimeSeriesCondition(
                graph, key="x", state=state, control=control
            )
        }
        super().__init__()


_TIME_RULE = {"time": {"n_subgraphs": 2, "unroll_length": 3, "n_windows": 2}}


class TwoDataProblem(BaseProblem):

    input_variables = ["a", "b", "c", "d"]
    output_variables = ["u", "v"]
    conditions = {}

    def __init__(self):
        self.conditions = {
            "first": InputTargetCondition(*_create_tensor_data()),
            "second": InputTargetCondition(*_create_tensor_data()),
        }
        super().__init__()


def test_pre_transform_tensor_condition():
    problem = _create_problem("tensor")
    name = next(iter(problem.conditions))
    raw = problem.conditions[name]._input.clone()
    received = []

    def double_input(data):
        received.append(data)
        return {**data, "input": data["input"] * 2}

    dm = DataModule(
        problem=problem,
        batch_size=10,
        shuffle=False,
        pre_transform=double_input,
    )
    dm.setup()
    # A second setup rebuilds the mini-batches: no double application
    dm.setup()

    # Applied once, to the whole tensor fields
    assert len(received) == 1
    assert set(received[0]) == {"input", "target"}
    assert received[0]["input"].shape[0] == n_samples

    # The condition's data and its mini-batches are transformed
    condition = problem.conditions[name]
    assert torch.allclose(condition._input, raw * 2)
    assert torch.allclose(condition.data[0]["input"], raw[:10] * 2)


def test_pre_transform_per_condition():
    problem = TwoDataProblem()
    raw_first = problem.conditions["first"]._input.clone()
    raw_second = problem.conditions["second"]._input.clone()

    def double_input(data):
        return {**data, "input": data["input"] * 2}

    dm = DataModule(problem=problem, pre_transform={"first": double_input})
    dm.setup()

    assert torch.allclose(problem.conditions["first"]._input, raw_first * 2)
    assert torch.allclose(problem.conditions["second"]._input, raw_second)


def test_pre_transform_callable_applies_to_every_condition():
    problem = TwoDataProblem()
    names = []

    def record(data):
        names.append(data["input"].shape)
        return data

    DataModule(problem=problem, pre_transform=record).setup()
    assert len(names) == len(problem.conditions)


def test_pre_transform_unknown_condition_raises():
    problem = _create_problem("pinn")

    with pytest.raises(ValueError, match="unknown conditions"):
        DataModule(
            problem=problem, pre_transform={"missing": lambda data: data}
        )


@pytest.mark.parametrize("per_condition", [False, True])
def test_pre_transform_domain_condition_raises(per_condition):
    # Domain conditions store no data: their points are sampled
    problem = _create_problem("pinn")
    transform = {"D": lambda data: data} if per_condition else lambda d: d

    dm = DataModule(problem=problem, pre_transform=transform)
    with pytest.raises(NotImplementedError):
        dm.setup()


def test_pre_transform_graph_time_series_whole_graph():
    problem = GraphTimeSeriesProblem()
    received = []

    def normalize(graph):
        received.append(graph)
        x = graph.x
        graph.x = LabelTensor(
            (x.as_subclass(torch.Tensor) - 0.5) / 2.0, labels=x.labels
        )
        return graph

    dm = DataModule(
        problem=problem, mini_batch_rule=_TIME_RULE, pre_transform=normalize
    )
    dm.setup()
    dm.setup()

    # Applied once, to the whole graph [n_nodes, n_times, n_features]
    assert len(received) == 1
    assert received[0].x.shape == (20, 10, 2)

    # The windows are built from the transformed graph, labels are kept
    x = problem.conditions["time"].data[0].x
    assert x.labels == ["u", "v"]
    assert x.max() <= 0.25


def test_pre_transform_graph_node_attribute_reaches_subgraphs():
    # A node attribute added to the whole graph is cut with each subgraph
    problem = GraphTimeSeriesProblem()

    def add_mask(graph):
        graph.mask = torch.arange(graph.x.shape[0]) % 2 == 0
        return graph

    dm = DataModule(
        problem=problem, mini_batch_rule=_TIME_RULE, pre_transform=add_mask
    )
    dm.setup()

    for subgraph in problem.conditions["time"].data:
        assert subgraph.mask.shape == (subgraph.x.shape[2],)


def _add_column_w(graph):
    x = graph.x
    extra = torch.zeros(*x.shape[:-1], 1)
    graph.x = LabelTensor(
        torch.cat([x.as_subclass(torch.Tensor), extra], dim=-1),
        x.labels + ["w"],
    )
    return graph


def _labels_received_by_model(condition):
    # Run evaluate with a solver that records the labels of its input
    received = []

    class Solver:
        def forward(self, batch):
            received.append(batch.x.labels)
            return batch.x.extract(["u", "v"])

    condition.evaluate(condition.data[0], Solver())
    return received


def test_pre_transform_graph_time_series_declared_column_reaches_model():
    # "w" does not exist when the condition is created: it is added by the
    # transform, and its label is declared as control beforehand
    problem = GraphTimeSeriesProblem(state=["u", "v"], control=["w"])
    dm = DataModule(
        problem=problem,
        mini_batch_rule=_TIME_RULE,
        pre_transform=_add_column_w,
    )
    dm.setup()

    condition = problem.conditions["time"]
    assert condition.data[0].x.labels == ["u", "v", "w"]

    # The model receives the state and the added control column
    received = _labels_received_by_model(condition)
    assert received
    assert all(labels == ["u", "v", "w"] for labels in received)


def test_pre_transform_graph_time_series_undeclared_column_is_ignored():
    # The state defaults to the columns at creation, ["u", "v"]: a column added
    # by the transform and declared neither as state nor as control is kept in
    # the mini-batch but never passed to the model
    problem = GraphTimeSeriesProblem()
    dm = DataModule(
        problem=problem,
        mini_batch_rule=_TIME_RULE,
        pre_transform=_add_column_w,
    )
    dm.setup()

    condition = problem.conditions["time"]
    assert condition.data[0].x.labels == ["u", "v", "w"]
    received = _labels_received_by_model(condition)
    assert received
    assert all(labels == ["u", "v"] for labels in received)


def test_has_batch_size():
    problem = _create_problem("pinn")

    assert not DataModule(problem=problem).has_batch_size
    assert DataModule(problem=problem, batch_size=5).has_batch_size
    assert DataModule(
        problem=problem, mini_batch_rule={"D": {"batch_size": 5}}
    ).has_batch_size
