import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

from tests import check

# --- alias_copy ---


def test_alias_copy_simple(target: str) -> None:
    class AliasCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.alias_copy(input)

    check(AliasCopySimpleNet(), torch.randn(2, 3), target=target)


# --- argwhere ---


def test_argwhere_simple(target: str) -> None:
    class ArgwhereSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.argwhere(input)

    check(ArgwhereSimpleNet(), torch.tensor([1, 0, 1]), target=target)


def test_argwhere_bigger(target: str) -> None:
    class ArgwhereBiggerNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.argwhere(input)

    check(ArgwhereBiggerNet(), torch.tensor([[1, 0, 1], [0, 1, 1]]), target=target)


# --- as_strided_copy ---


def test_as_strided_copy_simple(target: str) -> None:
    class AsStridedCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.as_strided_copy(input, (2, 2), (1, 2))

    check(AsStridedCopySimpleNet(), torch.randn(3, 3), target=target)


def test_as_strided_copy_offset(target: str) -> None:
    class AsStridedCopyOffsetNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.as_strided_copy(input, (2, 2), (1, 2), 1)

    check(AsStridedCopyOffsetNet(), torch.randn(3, 3), target=target)


# --- as_strided_scatter ---


@pytest.mark.skip(reason="Needs support for aten.as_strided_scatter.default")
def test_as_strided_scatter_simple(target: str) -> None:
    class AsStridedScatterSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
            return torch.as_strided_scatter(input, src, (2, 2), (1, 2))

    check(
        AsStridedScatterSimpleNet(),
        *(torch.zeros(3, 3), torch.add(torch.arange(4).reshape(2, 2), 1)),
        target=target,
    )


@pytest.mark.skip(reason="Needs support for aten.as_strided_scatter.default")
def test_as_strided_scatter_offset(target: str) -> None:
    class AsStridedScatterOffsetNet(nn.Module):
        def forward(self, input: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
            return torch.as_strided_scatter(input, src, (2, 2), (1, 2), 1)

    check(
        AsStridedScatterOffsetNet(),
        *(torch.zeros(3, 3), torch.add(torch.arange(4).reshape(2, 2), 1)),
        target=target,
    )


# --- cat ---


def test_cat_simple(target: str) -> None:
    class CatSimpleNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.cat((input1, input2), 0)

    check(CatSimpleNet(), *(torch.randn(2, 3), torch.randn(2, 3)), target=target)


def test_cat_dim_1(target: str) -> None:
    class CatDim1Net(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.cat((input1, input2), 1)

    check(CatDim1Net(), *(torch.randn(2, 3), torch.randn(2, 3)), target=target)


def test_cat_dim_neg1(target: str) -> None:
    class CatDimNeg1Net(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.cat((input1, input2), -1)

    check(CatDimNeg1Net(), *(torch.randn(2, 3), torch.randn(2, 3)), target=target)


def test_cat_dim_neg_double(target: str) -> None:
    class CatDimNegDouble(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.cat((input, input), -1)

    check(CatDimNegDouble(), torch.randn(1, 39, 64), target=target)


def test_cat_many(target: str) -> None:
    class CatManyNet(nn.Module):
        def forward(self, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
            return torch.cat(inputs, 0)

    x = torch.randn(2, 3)
    check(CatManyNet(), (x, x, x, x, x, x, x, x, x, x), target=target)


def test_cat_empty(target: str) -> None:
    class CatEmptyNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.cat((input1, input2), 0)

    check(CatEmptyNet(), *(torch.rand(2, 3), torch.randn(0)), target=target)


# --- concat ---


def test_concat_simple(target: str) -> None:
    class ConcatSimpleNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.concat((input1, input2), 0)

    check(ConcatSimpleNet(), *(torch.randn(2, 3), torch.randn(2, 3)), target=target)


# --- concatenate ---


def test_concatenate_simple(target: str) -> None:
    class ConcatenateSimpleNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.concatenate((input1, input2), 0)

    check(
        ConcatenateSimpleNet(), *(torch.randn(2, 3), torch.randn(2, 3)), target=target
    )


# --- chunk ---


def test_chunk_simple(target: str) -> None:
    class ChunkSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.chunk(input, 6)

    check(ChunkSimpleNet(), torch.arange(11), target=target)


def test_chunk_evenly(target: str) -> None:
    class ChunkEvenlyNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.chunk(input, 6)

    check(ChunkEvenlyNet(), torch.arange(12), target=target)


# --- detach ---


def test_detach_simple(target: str) -> None:
    class DetachSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.detach(input)

    check(DetachSimpleNet(), torch.randn(2, 3), target=target)


# --- detach_copy ---


def test_detach_copy_simple(target: str) -> None:
    class DetachCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.detach_copy(input)

    check(DetachCopySimpleNet(), torch.randn(2, 3), target=target)


# --- diagonal_copy ---


def test_diagonal_copy_simple(target: str) -> None:
    class DiagonalCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.diagonal_copy(input)

    check(DiagonalCopySimpleNet(), torch.randn(3, 3), target=target)


def test_diagonal_copy_offset(target: str) -> None:
    class DiagonalCopyOffsetNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.diagonal_copy(input, 1)

    check(DiagonalCopyOffsetNet(), torch.randn(3, 3), target=target)


def test_diagonal_copy_2d_non_quadratic(target: str) -> None:
    class DiagonalCopy2DNonQuadraticNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.diagonal_copy(input, 1, 1, 0)

    check(DiagonalCopy2DNonQuadraticNet(), torch.randn(2, 5), target=target)


def test_diagonal_copy_4d_non_quadratic(target: str) -> None:
    class DiagonalCopy4DNonQuadraticNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.diagonal_copy(input, offset=-1, dim1=1, dim2=2)

    check(DiagonalCopy4DNonQuadraticNet(), torch.randn(2, 5, 4, 2), target=target)


# --- dsplit ---


def test_dsplit_simple(target: str) -> None:
    class DSplitSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.dsplit(input, 2)

    check(DSplitSimpleNet(), torch.arange(16.0).reshape(2, 2, 4), target=target)


def test_dsplit_list(target: str) -> None:
    class DSplitListNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.dsplit(input, [3, 6])

    check(DSplitListNet(), torch.arange(16.0).reshape(2, 2, 4), target=target)


# --- column_stack ---


def test_column_stack_simple(target: str) -> None:
    class ColumnStackSimpleNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.column_stack((input1, input2))

    check(
        ColumnStackSimpleNet(),
        *(torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])),
        target=target,
    )


def test_column_stack_complex(target: str) -> None:
    class ColumnStackComplexNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.column_stack((input1, input2, input2))

    check(
        ColumnStackComplexNet(),
        *(torch.arange(5), torch.arange(10).reshape(5, 2)),
        target=target,
    )


# --- dstack ---


def test_dstack_simple(target: str) -> None:
    class DStackSimpleNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.dstack((input1, input2))

    check(
        DStackSimpleNet(),
        *(torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])),
        target=target,
    )


def test_dstack_higher_dim(target: str) -> None:
    class DStackHigherDimNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.dstack((input1, input2))

    check(
        DStackHigherDimNet(),
        *(torch.tensor([[1], [2], [3]]), torch.tensor([[4], [5], [6]])),
        target=target,
    )


# --- expand_copy ---


def test_expand_copy_simple(target: str) -> None:
    class ExpandCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.expand_copy(input, (3, 4))

    check(ExpandCopySimpleNet(), torch.tensor([[1], [2], [3]]), target=target)


def test_expand_copy_neg_dim(target: str) -> None:
    class ExpandCopyNegDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.expand_copy(input, (-1, 4))

    check(ExpandCopyNegDimNet(), torch.tensor([[1], [2], [3]]), target=target)


def test_expand_copy_implicit(target: str) -> None:
    class ExpandCopyImplicitNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.expand_copy(input, (3, 4), implicit=True)

    check(ExpandCopyImplicitNet(), torch.tensor([[1], [2], [3]]), target=target)


# --- fill ---


@pytest.mark.minimum_pytorch_version((2, 13, 0))
def test_fill_simple(target: str) -> None:
    class FillSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.fill(input, 3.141592)

    check(FillSimpleNet(), torch.ones(2, 3), target=target)


# --- gather ---


@pytest.mark.skip(reason="Needs support for aten.gather.default")
def test_gather_simple(target: str) -> None:
    class GatherSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.gather(input, 1, torch.tensor([[0, 0], [1, 0]]))

    check(GatherSimpleNet(), torch.tensor([[1, 2], [3, 4]]), target=target)


# --- hsplit ---


def test_hsplit_simple(target: str) -> None:
    class HSplitSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.hsplit(input, 2)

    check(HSplitSimpleNet(), torch.arange(16.0).reshape(4, 4), target=target)


def test_hsplit_list(target: str) -> None:
    class HSplitListNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.hsplit(input, [3, 6])

    check(HSplitListNet(), torch.arange(16.0).reshape(4, 4), target=target)


# --- hstack ---


def test_hstack_simple(target: str) -> None:
    class HStackSimpleNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.hstack((input1, input2))

    check(
        HStackSimpleNet(),
        *(torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])),
        target=target,
    )


def test_hstack_higher_dim(target: str) -> None:
    class HStackHigherDimNet(nn.Module):
        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            return torch.hstack((input1, input2))

    check(
        HStackHigherDimNet(),
        *(torch.tensor([[1], [2], [3]]), torch.tensor([[4], [5], [6]])),
        target=target,
    )


# --- index_add ---


@pytest.mark.skip(reason="Needs support for aten.index_put.default")
def test_index_add_simple(target: str) -> None:
    class IndexAddSimpleNet(nn.Module):
        def forward(
            self, input: torch.Tensor, index: torch.Tensor, source: torch.Tensor
        ) -> torch.Tensor:
            return torch.index_add(input, 0, index, source)

    check(
        IndexAddSimpleNet(),
        *(
            torch.ones(5, 3),
            torch.tensor([0, 4, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        ),
        target=target,
    )


@pytest.mark.skip(reason="Needs support for aten.index_put.default")
def test_index_add_alpha_neg(target: str) -> None:
    class IndexAddAlphaNegNet(nn.Module):
        def forward(
            self, input: torch.Tensor, index: torch.Tensor, source: torch.Tensor
        ) -> torch.Tensor:
            return torch.index_add(input, 0, index, source, alpha=-1)

    check(
        IndexAddAlphaNegNet(),
        *(
            torch.ones(5, 3),
            torch.tensor([0, 4, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        ),
        target=target,
    )


# --- index_copy ---


@pytest.mark.skip(reason="Needs support for aten.index_put.default")
def test_index_copy_simple(target: str) -> None:
    class IndexCopySimpleNet(nn.Module):
        def forward(
            self, input: torch.Tensor, index: torch.Tensor, source: torch.Tensor
        ) -> torch.Tensor:
            return torch.index_copy(input, 0, index, source)

    check(
        IndexCopySimpleNet(),
        *(
            torch.ones(5, 3),
            torch.tensor([0, 4, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        ),
        target=target,
    )


# --- index_put_ ---


@pytest.mark.skip(reason="Needs support for aten.index_put.default")
def test_index_put__simple(target: str) -> None:
    class IndexPut_SimpleNet(nn.Module):
        def forward(
            self, input: torch.Tensor, indices: torch.Tensor, values: torch.Tensor
        ):
            return torch.index_put_(input, (indices,), values)

    check(
        IndexPut_SimpleNet(),
        *(
            torch.ones(5, 3),
            torch.tensor([0, 4, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        ),
        target=target,
    )


@pytest.mark.skip(reason="Needs support for aten.index_put.default")
def test_index_put__accumulate(target: str) -> None:
    class IndexPut_AccumulateNet(nn.Module):
        def forward(
            self, input: torch.Tensor, indices: torch.Tensor, values: torch.Tensor
        ):
            return torch.index_put_(input, (indices,), values, accumulate=True)

    check(
        IndexPut_AccumulateNet(),
        *(
            torch.ones(5, 3),
            torch.tensor([0, 4, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        ),
        target=target,
    )


@pytest.mark.skip(reason="Needs support for aten.index_put.default")
def test_index_put_multi_indices(target: str) -> None:
    class IndexPut_MultiIndicesNet(nn.Module):
        def forward(
            self,
            input: torch.Tensor,
            indices1: torch.Tensor,
            indices2: torch.Tensor,
            values: torch.Tensor,
        ):
            return torch.index_put_(input, (indices1, indices2), values)

    check(
        IndexPut_MultiIndicesNet(),
        *(
            torch.ones(5, 3, 3),
            torch.tensor([0, 4, 2]),
            torch.tensor([2, 1, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        ),
        target=target,
    )


@pytest.mark.skip(reason="Needs support for aten.index_put.default")
def test_index_put_multi_indices_accumulate(target: str) -> None:
    class IndexPut_MultiIndicesAccumulateNet(nn.Module):
        def forward(
            self,
            input: torch.Tensor,
            indices1: torch.Tensor,
            indices2: torch.Tensor,
            values: torch.Tensor,
        ):
            return torch.index_put_(
                input, (indices1, indices2), values, accumulate=True
            )

    check(
        IndexPut_MultiIndicesAccumulateNet(),
        *(
            torch.ones(5, 3, 3),
            torch.tensor([0, 4, 2]),
            torch.tensor([2, 1, 2]),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float),
        ),
        target=target,
    )


# --- index_reduce ---


@pytest.mark.skip(reason="Needs support for aten.index_reduce.default")
def test_index_reduce_simple(target: str) -> None:
    class IndexReduceSimpleNet(nn.Module):
        def forward(
            self, input: torch.Tensor, index: torch.Tensor, source: torch.Tensor
        ) -> torch.Tensor:
            return torch.index_reduce(input, 0, index, source, "prod")

    check(
        IndexReduceSimpleNet(),
        *(
            torch.empty(5, 3).fill_(2),
            torch.tensor([0, 4, 2, 0]),
            torch.tensor(
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=torch.float
            ),
        ),
        target=target,
    )


@pytest.mark.skip(reason="Needs support for aten.index_reduce.default")
def test_index_reduce_exclude_self(target: str) -> None:
    class IndexReduceExcludeSelf(nn.Module):
        def forward(
            self, input: torch.Tensor, index: torch.Tensor, source: torch.Tensor
        ) -> torch.Tensor:
            return torch.index_reduce(
                input, 0, index, source, "prod", include_self=False
            )

    check(
        IndexReduceExcludeSelf(),
        *(
            torch.empty(5, 3).fill_(2),
            torch.tensor([0, 4, 2, 0]),
            torch.tensor(
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=torch.float
            ),
        ),
        target=target,
    )


# --- index_select ---


def test_index_select_simple(target: str) -> None:
    class IndexSelectSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
            return torch.index_select(input, 0, indices)

    check(
        IndexSelectSimpleNet(),
        *(torch.randn(3, 4), torch.tensor([0, 2])),
        target=target,
    )


def test_index_select_dim(target: str) -> None:
    class IndexSelectDimNet(nn.Module):
        def forward(self, input: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
            return torch.index_select(input, 1, indices)

    check(
        IndexSelectDimNet(),
        *(torch.randn(3, 4), torch.tensor([0, 2])),
        target=target,
    )


# --- masked_fill ---


def test_masked_fill_simple(target: str) -> None:
    class MaskedFillSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.masked_fill(input, mask, 3.0)

    check(
        MaskedFillSimpleNet(),
        *(torch.randn(2, 3), torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.bool)),
        target=target,
    )


def test_masked_fill_broadcast(target: str) -> None:
    class MaskedFillBroadcastNet(nn.Module):
        def forward(self, input: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.masked_fill(input, mask, 3.0)

    check(
        MaskedFillBroadcastNet(),
        *(torch.randn(2, 3), torch.tensor([1, 0, 1], dtype=torch.bool)),
        target=target,
    )


# --- masked_select ---


def test_masked_select_simple(target: str) -> None:
    class MaskedSelectSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.masked_select(input, mask)

    x = torch.randn(3, 4)
    check(MaskedSelectSimpleNet(), *(x, x.ge(0.5)), target=target)


# --- movedim ---


def test_movedim_simple(target: str) -> None:
    class MovedimSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.movedim(input, 1, 0)

    check(MovedimSimpleNet(), torch.randn(3, 2, 1), target=target)


def test_movedim_tuple(target: str) -> None:
    class MovedimTupleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.movedim(input, (1, 2), (0, 1))

    check(MovedimTupleNet(), torch.randn(3, 2, 1), target=target)


# --- moveaxis ---


def test_moveaxis_simple(target: str) -> None:
    class MoveaxisSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.moveaxis(input, 1, 0)

    check(MoveaxisSimpleNet(), torch.randn(3, 2, 1), target=target)


def test_moveaxis_tuple(target: str) -> None:
    class MoveaxisTupleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.moveaxis(input, (1, 2), (0, 1))

    check(MoveaxisTupleNet(), torch.randn(3, 2, 1), target=target)


# --- narrow ---


def test_narrow_simple(target: str) -> None:
    class NarrowSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.narrow(input, 0, 0, 2)

    check(
        NarrowSimpleNet(),
        torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        target=target,
    )


def test_narrow_start(target: str) -> None:
    class NarrowStartNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.narrow(input, 1, 1, 2)

    check(
        NarrowStartNet(),
        torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        target=target,
    )


def test_narrow_start_neg(target: str) -> None:
    class NarrowStartNegNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.narrow(input, -1, torch.tensor(-1), 1)

    check(
        NarrowStartNegNet(),
        torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        target=target,
    )


# --- narrow_copy ---


def test_narrow_copy_simple(target: str) -> None:
    class NarrowCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.narrow_copy(input, 0, 0, 2)

    check(
        NarrowCopySimpleNet(),
        torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        target=target,
    )


def test_narrow_copy_start(target: str) -> None:
    class NarrowCopyStartNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.narrow_copy(input, 1, 1, 2)

    check(
        NarrowCopyStartNet(),
        torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        target=target,
    )


def test_narrow_copy_start_neg(target: str) -> None:
    class NarrowCopyStartNegNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.narrow_copy(input, -1, -1, 1)

    check(
        NarrowCopyStartNegNet(),
        torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        target=target,
    )


# --- nonzero ---


def test_nonzero_simple(target: str) -> None:
    class NonzeroSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.nonzero(input)

    check(NonzeroSimpleNet(), torch.tensor([1, 1, 1, 0, 1]), target=target)


def test_nonzero_multidim(target: str) -> None:
    class NonzeroMultidimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.nonzero(input)

    check(
        NonzeroMultidimNet(),
        torch.tensor(
            [
                [0.6, 0.0, 0.0, 0.0],
                [0.0, 0.4, 0.0, 0.0],
                [0.0, 0.0, 1.2, 0.0],
                [0.0, 0.0, 0.0, -0.4],
            ]
        ),
        target=target,
    )


def test_nonzero_tuple(target: str) -> None:
    class NonzeroTupleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.nonzero(input, as_tuple=True)

    check(NonzeroTupleNet(), torch.tensor([1, 1, 1, 0, 1]), target=target)


def test_nonzero_tuple_multidim(target: str) -> None:
    class NonzeroTupleMultidimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.nonzero(input, as_tuple=True)

    check(
        NonzeroTupleMultidimNet(),
        torch.tensor(
            [
                [0.6, 0.0, 0.0, 0.0],
                [0.0, 0.4, 0.0, 0.0],
                [0.0, 0.0, 1.2, 0.0],
                [0.0, 0.0, 0.0, -0.4],
            ]
        ),
        target=target,
    )


def test_nonzero_tuple_value(target: str) -> None:
    class NonzeroTupleValueNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.nonzero(input, as_tuple=True)

    check(NonzeroTupleValueNet(), torch.tensor(5), target=target)


# --- nonzero_static ---


@pytest.mark.skip(reason="Needs support for aten.nonzero_static.default")
def test_nonzero_static_simple(target: str) -> None:
    class NonzeroStaticSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.nonzero_static(input, size=4)

    check(NonzeroStaticSimpleNet(), torch.tensor([[1, 0], [3, 2]]), target=target)


@pytest.mark.skip(reason="Needs support for aten.nonzero_static.default")
def test_nonzero_static_truncating(target: str) -> None:
    class NonzeroStaticTruncatingNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.nonzero_static(input, size=2)

    check(NonzeroStaticTruncatingNet(), torch.tensor([[1, 0], [3, 2]]), target=target)


@pytest.mark.skip(reason="Needs support for aten.nonzero_static.default")
def test_nonzero_static_zero_size(target: str) -> None:
    class NonzeroStaticZeroSizeNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.nonzero_static(input, size=0)

    check(NonzeroStaticZeroSizeNet(), torch.tensor([10]), target=target)


@pytest.mark.skip(reason="Needs support for aten.nonzero_static.default")
def test_nonzero_static_zero_rank(target: str) -> None:
    class NonzeroStaticZeroRankNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.nonzero_static(input, size=2)

    check(NonzeroStaticZeroRankNet(), torch.tensor(10), target=target)


# --- permute ---


def test_permute_simple(target: str) -> None:
    class PermuteSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.permute(input, (2, 0, 1))

    check(PermuteSimpleNet(), torch.randn(2, 3, 5), target=target)


def test_permute_view(target: str) -> None:
    class PermuteViewNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            input = input.view(2, 3, 5)
            return torch.permute(input, (2, 0, 1))

    check(PermuteViewNet(), torch.randn(2, 3, 5), target=target)


# --- permute_copy ---


def test_permute_copy_simple(target: str) -> None:
    class PermuteCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.permute_copy(input, (2, 0, 1))

    check(PermuteCopySimpleNet(), torch.randn(2, 3, 5), target=target)


def test_permute_copy_view(target: str) -> None:
    class PermuteCopyViewNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            input = input.view(2, 3, 5)
            return torch.permute_copy(input, (2, 0, 1))

    check(PermuteCopyViewNet(), torch.randn(2, 3, 5), target=target)


# --- slice_copy ---


def test_slice_copy_simple(target: str) -> None:
    class SliceCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.slice_copy(input, 0, 1, 7, 2)

    check(SliceCopySimpleNet(), torch.arange(10), target=target)


def test_slice_copy_negative_start(target: str) -> None:
    class SliceCopyNegativeStartNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.slice_copy(input, 0, -2, 10)

    check(SliceCopyNegativeStartNet(), torch.arange(10), target=target)


def test_slice_copy_unbound_start(target: str) -> None:
    class SliceCopyUnboundStartNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.slice_copy(input, end=5)

    check(SliceCopyUnboundStartNet(), torch.arange(10), target=target)


def test_slice_copy_unbound_end(target: str) -> None:
    class SliceCopyUnboundEndNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.slice_copy(input, start=5)

    check(SliceCopyUnboundEndNet(), torch.arange(10), target=target)


def test_slice_copy_assumed_dim(target: str) -> None:
    class SliceCopyAssumedDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.slice_copy(input, start=1, end=2)

    check(
        SliceCopyAssumedDimNet(),
        torch.tensor([[[1], [2], [3]], [[4], [5], [6]]]),
        target=target,
    )


def test_slice_copy_dim1(target: str) -> None:
    class SliceCopyDim1Net(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.slice_copy(input, 1, 1, 4)

    check(SliceCopyDim1Net(), torch.arange(10).reshape(2, 5), target=target)


def test_slice_copy_multi(target: str) -> None:
    class SliceCopyMultiNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            tmp: torch.Tensor = torch.slice_copy(input, 0, 1, 4)
            return torch.slice_copy(tmp, 1, 1, 3)

    check(SliceCopyMultiNet(), torch.arange(20).reshape(5, 4), target=target)


# --- split ---


def test_split_simple(target: str) -> None:
    class SplitSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split(input, 2)

    check(SplitSimpleNet(), torch.arange(10).reshape(5, 2), target=target)


def test_split_sections(target: str) -> None:
    class SplitSectionsNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split(input, [1, 4])

    check(SplitSectionsNet(), torch.arange(10).reshape(5, 2), target=target)


def test_split_dim(target: str) -> None:
    class SplitDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split(input, 2, dim=1)

    check(SplitDimNet(), torch.arange(20).reshape(5, 4), target=target)


def test_split_neg_dim(target: str) -> None:
    class SplitNegDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split(input, 2, dim=-1)

    check(SplitNegDimNet(), torch.arange(20).reshape(5, 4), target=target)


# --- split_with_sizes ---


def test_split_with_sizes_simple(target: str) -> None:
    class SplitWithSizesSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split_with_sizes(input, [2, 2, 1])

    check(SplitWithSizesSimpleNet(), torch.arange(10).reshape(5, 2), target=target)


def test_split_with_sizes_dim(target: str) -> None:
    class SplitWithSizesDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split_with_sizes(input, [2, 2], dim=1)

    check(SplitWithSizesDimNet(), torch.arange(20).reshape(5, 4), target=target)


def test_split_with_sizes_neg_dim(target: str) -> None:
    class SplitWithSizesNegDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split_with_sizes(input, [2, 2], dim=-1)

    check(SplitWithSizesNegDimNet(), torch.arange(20).reshape(5, 4), target=target)


def test_split_with_sizes_empty_size(target: str) -> None:
    class SplitWithSizesEmptySizeNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split_with_sizes(input, [2, 0, 2, 1])

    check(SplitWithSizesEmptySizeNet(), torch.arange(10).reshape(5, 2), target=target)


# --- split_with_sizes_copy ---


def test_split_with_sizes_copy_simple(target: str) -> None:
    class SplitWithSizesCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split_with_sizes_copy(input, [2, 2, 1])  # type: ignore

    check(SplitWithSizesCopySimpleNet(), torch.arange(10).reshape(5, 2), target=target)


def test_split_with_sizes_copy_dim(target: str) -> None:
    class SplitWithSizesCopyDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split_with_sizes_copy(input, [2, 2], dim=1)  # type: ignore

    check(SplitWithSizesCopyDimNet(), torch.arange(20).reshape(5, 4), target=target)


def test_split_with_sizes_copy_neg_dim(target: str) -> None:
    class SplitWithSizesCopyNegDimNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split_with_sizes_copy(input, [2, 2], dim=-1)  # type: ignore

    check(SplitWithSizesCopyNegDimNet(), torch.arange(20).reshape(5, 4), target=target)


def test_split_with_sizes_copy_empty_size(target: str) -> None:
    class SplitWithSizesCopyEmptySizeNet(nn.Module):
        def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.split_with_sizes_copy(input, [2, 0, 2, 1])  # type: ignore

    check(
        SplitWithSizesCopyEmptySizeNet(), torch.arange(10).reshape(5, 2), target=target
    )


# --- squeeze ---


def test_squeeze_simple(target: str) -> None:
    class SqueezeSimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.squeeze(input)

    check(SqueezeSimpleNet(), torch.randn(2, 1, 2, 1, 2), target=target)


def test_squeeze_0(target: str) -> None:
    class Squeeze0Net(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.squeeze(input, 0)

    check(Squeeze0Net(), torch.randn(2, 1, 2, 1, 2), target=target)


def test_squeeze_1(target: str) -> None:
    class Squeeze1Net(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.squeeze(input, 1)

    check(Squeeze1Net(), torch.randn(2, 1, 2, 1, 2), target=target)


def test_squeeze_tuple(target: str) -> None:
    class SqueezeTupleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.squeeze(input, (1, 2, 3))

    check(SqueezeTupleNet(), torch.randn(2, 1, 2, 1, 2), target=target)


# --- unsqueeze ---


def test_unsqueeze_0(target: str) -> None:
    class Unsqueeze0Net(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.unsqueeze(input, 0)

    check(Unsqueeze0Net(), torch.tensor([1, 2, 3, 4]), target=target)


def test_unsqueeze_1(target: str) -> None:
    class Unsqueeze1Net(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.unsqueeze(input, 1)

    check(Unsqueeze1Net(), torch.tensor([1, 2, 3, 4]), target=target)


# --- view_copy ---


def test_view_copy_simple(target: str) -> None:
    class ViewCopySimpleNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.view_copy(input, [2, 3, 4])

    check(ViewCopySimpleNet(), torch.randn(2, 3, 4), target=target)


def test_view_copy_permute(target: str) -> None:
    class ViewCopyPermuteNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.view_copy(input, [4, 3, 2])

    check(ViewCopyPermuteNet(), torch.randn(2, 3, 4), target=target)


def test_view_copy_squeeze(target: str) -> None:
    class ViewCopySqueezeNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.view_copy(input, [2, 3, 4])

    check(ViewCopySqueezeNet(), torch.randn(2, 1, 3, 4), target=target)


def test_view_copy_unsqueeze(target: str) -> None:
    class ViewCopyUnsqueezeNet(nn.Module):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return torch.view_copy(input, [2, 3, 1, 4])

    check(ViewCopyUnsqueezeNet(), torch.randn(2, 3, 4), target=target)


# --- where ---


def test_where_simple(target: str) -> None:
    class WhereSimpleNet(nn.Module):
        def forward(
            self, condition: torch.Tensor, input: torch.Tensor, other: torch.Tensor
        ) -> torch.Tensor:
            return torch.where(condition, input, other)

    check(
        WhereSimpleNet(),
        *(
            torch.tensor([True, False]),
            torch.tensor([1.0, 2.0]),
            torch.tensor([3.0, 4.0]),
        ),
        target=target,
    )


def test_where_constants(target: str) -> None:
    class WhereConstantsNet(nn.Module):
        def forward(
            self, condition: torch.Tensor, input: torch.Tensor, other: torch.Tensor
        ) -> torch.Tensor:
            return torch.where(condition, input, other)

    check(
        WhereConstantsNet(),
        *(
            torch.tensor([[True, False], [False, True]]),
            torch.tensor(1.0),
            torch.tensor(0.0),
        ),
        target=target,
    )


def test_where_condition_broadcast(target: str) -> None:
    class WhereConditionBroadcastNet(nn.Module):
        def forward(
            self, condition: torch.Tensor, input: torch.Tensor, other: torch.Tensor
        ) -> torch.Tensor:
            return torch.where(condition, input, other)

    check(
        WhereConditionBroadcastNet(),
        *(
            torch.tensor([[True, False]]),
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        ),
        target=target,
    )


def test_where_input_broadcast(target: str) -> None:
    class WhereConditionBroadcastNet(nn.Module):
        def forward(
            self, condition: torch.Tensor, input: torch.Tensor, other: torch.Tensor
        ) -> torch.Tensor:
            return torch.where(condition, input, other)

    check(
        WhereConditionBroadcastNet(),
        *(
            torch.tensor([[True, False], [False, True]]),
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([[5.0, 6.0]]),
        ),
        target=target,
    )
