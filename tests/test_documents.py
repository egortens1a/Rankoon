import polars as pl
import pytest
from polars.testing import assert_frame_equal

from rankoon.retrieval.document import build_product_documents

PRODUCT_SCHEMA = {
    "product_id": pl.Int64,
    "product_name": pl.String,
    "product_description": pl.String,
}


def _products(rows: list[tuple[int | None, str | None, str | None]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=PRODUCT_SCHEMA, orient="row")


def test_build_product_documents_joins_name_and_description() -> None:
    products = _products([(10, "Leather Chair", "Black upholstery")])

    result = build_product_documents(products)

    assert result.rows() == [(10, "Leather Chair Black upholstery")]


@pytest.mark.parametrize(
    "description", [None, "", " \t\n "], ids=["null", "empty", "whitespace-only"]
)
def test_build_product_documents_uses_name_when_description_is_blank(
    description: str | None,
) -> None:
    products = _products([(10, "Oak Table", description)])

    result = build_product_documents(products)

    assert result.rows() == [(10, "Oak Table")]


def test_build_product_documents_normalizes_whitespace_in_both_fields() -> None:
    products = _products([(10, " \tOffice\t\tChair\n", "\r\nAdjustable  height\t ")])

    result = build_product_documents(products)

    assert result.rows() == [(10, "Office Chair Adjustable height")]


def test_build_product_documents_preserves_case_punctuation_and_product_codes() -> None:
    products = _products(
        [(10, "Desk / Model X-200™", "Size: 120 cm; SKU #A-9.5 (EU).")]
    )

    result = build_product_documents(products)

    assert result.rows() == [(10, "Desk / Model X-200™ Size: 120 cm; SKU #A-9.5 (EU).")]


def test_build_product_documents_ignores_additional_columns_with_nulls() -> None:
    products = _products(
        [(10, "Desk", "Wood top"), (20, "Chair", "Steel legs")]
    ).with_columns(pl.Series("product_class", ["furniture", None]))

    result = build_product_documents(products)

    expected = pl.DataFrame(
        {"product_id": [10, 20], "text": ["Desk Wood top", "Chair Steel legs"]}
    )
    assert_frame_equal(result, expected)


def test_build_product_documents_returns_expected_schema_sorted_by_product_id() -> None:
    products = _products(
        [(30, "Chair", "Leather"), (10, "Desk", "Wood"), (20, "Lamp", "LED")]
    )

    result = build_product_documents(products)

    expected = pl.DataFrame(
        {
            "product_id": [10, 20, 30],
            "text": ["Desk Wood", "Lamp LED", "Chair Leather"],
        },
        schema={"product_id": pl.Int64, "text": pl.String},
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "name", [None, "", " \t\n "], ids=["null", "empty", "whitespace-only"]
)
def test_build_product_documents_rejects_blank_names(name: str | None) -> None:
    products = _products([(10, name, "Valid description")])

    with pytest.raises(ValueError):
        build_product_documents(products)


def test_build_product_documents_rejects_null_product_id() -> None:
    products = _products([(None, "Chair", "Leather")])

    with pytest.raises(ValueError):
        build_product_documents(products)


def test_build_product_documents_rejects_duplicate_product_ids() -> None:
    products = _products([(10, "Chair", "Leather"), (10, "Desk", "Wood")])

    with pytest.raises(ValueError):
        build_product_documents(products)


@pytest.mark.parametrize(
    "column", ["product_id", "product_name", "product_description"]
)
def test_build_product_documents_requires_all_input_columns(column: str) -> None:
    products = _products([(10, "Chair", "Leather")]).drop(column)

    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        build_product_documents(products)


def test_build_product_documents_preserves_output_schema_for_empty_catalog() -> None:
    result = build_product_documents(pl.DataFrame(schema=PRODUCT_SCHEMA))

    assert_frame_equal(
        result, pl.DataFrame(schema={"product_id": pl.Int64, "text": pl.String})
    )
