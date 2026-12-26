# House Price Predictor

![tests](https://github.com/MrMazen101/house-price-predictor/actions/workflows/tests.yml/badge.svg)

Estimates the price of a home in the Boston suburbs from its number of rooms, the poverty level of the neighbourhood
and the class sizes in local schools.

![The estimate changes with rooms, poverty level and class size](docs/demo.gif)

## Results

Tested on 98 homes the model did not train on:

| | Average error | R² |
|---|---|---|
| Always guess the average price | $120,967 | 0.00 |
| **Decision tree** | **$52,509** | **0.79** |

The tree depth is chosen by cross-validation. Deeper trees fit the training homes almost perfectly but do worse on
new ones, and the dashboard shows where that starts.

The dashboard also predicts each home ten times with models trained on different samples. A wide range is a warning
that the estimate depends on which homes the model happened to see.

## Limits

The data has only 489 homes and dates from the 1970s, with prices scaled for inflation. It is good for learning how
models behave, not for pricing a real home.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py     # dashboard
python model.py          # print the results
```

## Tests

```bash
pip install pytest
pytest
```

## Credits

The task and the simplified Boston housing data come from the Udacity Machine Learning Engineer Nanodegree.
