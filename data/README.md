# Data Directory

The restaurant dataset (`Dataset.csv`) is intentionally excluded from Git tracking to respect third-party data ownership and avoid redistributing external datasets without an explicit redistribution license.

## Local Setup

1. Obtain the Cognifyz Machine Learning internship `Dataset.csv` file from your Cognifyz internship package (Zomato-style restaurant metadata dataset).
2. Place the file at:
   ```text
   data/Dataset.csv
   ```
3. All scripts in `src/` resolve the dataset automatically from `data/Dataset.csv` relative to the project root.

## Expected Schema

`Dataset.csv` contains `9,551` rows and `21` columns:

| Column | Description |
| :--- | :--- |
| `Restaurant ID` | Unique restaurant identifier |
| `Restaurant Name` | Name of the restaurant |
| `Country Code` | Numeric country identifier |
| `City` | City name |
| `Address` | Street address |
| `Locality` | Neighborhood / locality name |
| `Locality Verbose` | Extended locality and city description |
| `Longitude` | Geographic longitude (`0` when missing) |
| `Latitude` | Geographic latitude (`0` when missing) |
| `Cuisines` | Comma-separated cuisine list (`9` missing rows) |
| `Average Cost for two` | Average meal cost for two in local currency |
| `Currency` | Local currency string |
| `Has Table booking` | `"Yes"` / `"No"` |
| `Has Online delivery` | `"Yes"` / `"No"` |
| `Is delivering now` | `"Yes"` / `"No"` |
| `Switch to order menu` | Constant `"No"` across dataset |
| `Price range` | Integer tier (`1` to `4`) |
| `Aggregate rating` | Target rating (`0.0` for unrated, `1.8–4.9` rated) |
| `Rating color` | Categorical color proxy for rating (excluded in Task 1) |
| `Rating text` | Categorical text proxy for rating (excluded in Task 1) |
| `Votes` | Total user votes |

