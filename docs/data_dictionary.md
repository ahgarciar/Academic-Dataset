# Data dictionary

The original institutional dataset cannot be publicly shared due to privacy restrictions. This repository includes a synthetic dataset with the same general structure used by the scripts.

| Column | Description |
|---|---|
| SHF | Academic shift encoded as a numeric value. |
| SEM | Academic semester. |
| PG-1 | First partial grade. |
| PG-2 | Second partial grade. |
| PG-3 | Third partial grade. |
| SEX | Student sex encoded as a numeric value. |
| IS_REG | Whether the student is regular in the academic trajectory. |
| IS_REEN | Whether the student is a re-enrollment student. |
| ATT_PCT | Attendance percentage. |
| AGE | Student age. |
| TCAR_* | One-hot encoded technical career variables. |
| AD_* | One-hot encoded academic department variables. |
| FG | Final grade class used as the supervised target. |
