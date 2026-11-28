import polars as pl


def build_product_documents(
    products: pl.DataFrame,
) -> pl.DataFrame:
    """Build searchable text documents from catalog products."""
    if any(products.select("product_id", "product_name").null_count().row(0)):
        raise ValueError("products contains null values")
    if (products["product_name"].str.strip_chars() == "").any():
        raise ValueError("empty or whitespace-only product_name")
    if products.select("product_id").is_duplicated().any():
        raise ValueError("product_id should be unique")

    return products.select(
        'product_id',
        (
            pl.col("product_name")
            + " "
            + pl.col("product_description").fill_null("")
        )
        .str.replace_all(r"\s+", " ").str.strip_chars()
        .alias("text")
    ).sort("product_id")
