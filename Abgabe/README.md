# Challenge 1 – Laser cutting: DXF geometry and customer orders

This project links the part geometry from DXF drawings with customer order data. It explores the data and estimates the production time of each order on a TRUMPF TruLaser Center 7030.

## Project structure

```
├── 10991360/                          # original DXF drawings (80 parts, input)
├── 10991360_editet/                   # cleaned DXF drawings (created by DXF_Analysis)
├── customers_sales.csv                # customer orders (input)
├── helpers.py                         # DXF and plotting helper functions
├── requirements.txt
├── DXF_Analysis.ipynb
├── data_preparation_final.ipynb
├── univariate_analysis_new.ipynb
├── bivariate_and_multivariate_analysis.ipynb
├── Outlier_detection.ipynb
├── trulaser_order_times.ipynb
├── customers_sales_with_dxf_data.xlsx # created by data_preparation_final
└── orders_with_times.xlsx             # created by trulaser_order_times
```

## Setup

You need Python 3.11 or newer.

Run the notebooks in this order, each from top to bottom ("Restart & Run All"):

| # | Notebook | Purpose | Input | Output |
|:-:|---       |---      |---    |---     |
| 1 | `DXF_Analysis.ipynb` | Inspects the DXF files (entity types, points, gaps, overlaps) and repairs Geo (2) | `10991360/` | `10991360_editet/` |
| 2 | `data_preparation_final.ipynb` | Computes the geometry features per part, validates the orders, corrects typos in customer and branch names, and merges orders with geometry | `10991360_editet/`, `customers_sales.csv` | `customers_sales_with_dxf_data.xlsx` |
| 3 | `univariate_analysis_new.ipynb` | Distribution of every attribute | `customers_sales_with_dxf_data.xlsx` | plots, tables |
| 4 | `bivariate_and_multivariate_analysis.ipynb` | Relationships between part geometry, order behaviour and customers | `customers_sales_with_dxf_data.xlsx` | plots, tables |
| 5 | `Outlier_detection.ipynb` | Checks the relevant attributes for outliers | `customers_sales_with_dxf_data.xlsx` | plots, tables |
| 6 | `trulaser_order_times.ipynb` | Estimates the production time per order (cutting, ejection, sheet changes) and ranks the orders by efficiency | `customers_sales_with_dxf_data.xlsx` | `orders_with_times.xlsx` |

Notebooks 3 to 6 only need `customers_sales_with_dxf_data.xlsx`, so you can also run them on their own.

## Notes

- **Repaired data:** `DXF_Analysis` copies the original drawings to `10991360_editet/` and removes two protruding lines in `Geo (2).DXF`. The original files are not changed.
- **Machine model:** The sheet size and the part size ranges of the ejection methods come from the published TRUMPF data. The cutting speed, the ejection times and the sheet change time are assumptions. All of them are set in step 1 of `trulaser_order_times.ipynb` and can be changed there.
- **Results:** The production times come from a simplified model. Use them to compare orders, not as exact machine times.
