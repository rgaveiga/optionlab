# CHANGELOG

## 1.10.1 (2026-12-30)

- Fixed `get_nonbusiness_days` counting US federal holidays instead of the days the New York Stock Exchange is closed: Good Friday is now discarded, and Columbus Day and Veterans Day are not. Results of `run_strategy` change if `start_date` and `target_date` (or an expiration date) have one of these days between them.

## 1.10.0 (2026-12-21)

- Several `run_strategy` calls on the same price domain (`min_stock`, `max_stock` and `price_step`) now share one cached stock price array instead of each making a copy; changing any of these inputs creates a new array.
- The array returned by `create_price_seq` (and so `Outputs.data.stock_price_array` and the prices from `get_pl`) is now read-only; in-place changes raise `ValueError`, so use `.copy()` to get a writable array.

## 1.9.14 (2026-12-21)

- Fix probability of touch at zero volatility or expiry.
- Preserve small negative Black–Scholes deltas for deep out-of-the-money puts that previously rounded to zero.

## 1.9.10 (2026-12-06)

- Fixed `get_probability_of_touch` raising `ValueError` when given an array of
  strikes; it now returns an array, matching `get_bs_info`

## 1.9.8 (2026-11-20)

- Corrected Black-Scholes ITM probabilities to return the undiscounted
  risk-neutral values `N(d2)` and `N(-d2)` when a dividend yield is present
- Corrected probability of touch to return the continuously monitored,
  risk-neutral first-passage probability
- Documented the probability measure and discounting conventions explicitly

## 1.9.7 (2026-11-11)

- Added `create_bs_option_chain` to generate equally spaced strike arrays and their Black-Scholes prices and Greeks using `get_bs_info`
- Added Monte Carlo simulations of the underlying asset price paths under the assumption of geometric brownian motion and risk neutrality
- Corresponding agente skills and examples were created

## 1.9.6 (2026-11-07)

- Added domain validation to `get_bs_info` for stock prices, strike prices, and volatility

## 1.9.5 (2026-11-01)

- Added `price_array.py` to generate terminal stock-price samples using a geometric brownian motion

## 1.9.2 (2026-10-31)

- Improved array-model performance by vectorizing profit-range grouping

## 1.9.1 (2026-09-09)

- Added the `optionlab-black-scholes` agent skill for theoretical option pricing, Greeks, probability of touch, and implied-volatility calculations
- Documented installation and usage of the Black-Scholes calculator skill alongside the strategy skill
- Added an iron condor example notebook

## 1.9.0 (2026-09-07)

- Added the `optionlab-strategy` agent skill with API references and runnable examples for strategy construction, result interpretation, and profit/loss plotting
- Documented agent skill installation from GitHub using `npx skills`
- Expanded core regression coverage for the nonsimultaneous call spread and short straddle examples
- Unified Black-Scholes profit probabilities, conditional expectations, and price ranges using exact target crossings and a shared piecewise-linear profile
- Made expiration metrics independent of the plotting domain and price resolution by including all strategy strikes
- Added adaptive pre-expiration integration with explicit probability and conditional-return error bounds, asymptotic tails, and convergence failures
- Handled deterministic Black-Scholes distributions and zero-volatility pricing, and stabilized right-tail probabilities and first moments
- Added independent analytical and quadrature regressions and documented risk-neutral, nominal-return, and numerical conventions

## 1.8.5 (2026-08-09)

- Vectorized Black-Scholes expected-return integration and replaced normal-distribution wrappers with `scipy.special.ndtr`
- Improved implied-volatility performance with a dedicated scalar Black-Scholes pricing path
- Reduced array-model allocations by reusing output buffers and calculating option payoffs in place with `numpy.maximum`
- Added regression tests for reusable profit-profile output buffers

## 1.8.0 (2026-07-24)

- Added the `price_step` attribute to `Inputs` and to `create_price_seq` to support configurable stock-price resolution
- Improved array-model performance by accumulating terminal profits directly in `strategy_profit_mc`, avoiding the per-leg `profit_mc` matrix
- Added tests and benchmarks for price resolution, CPU usage, memory usage, Covered Calls, and Calendar Spreads

## 1.7.0 (2026-07-09)

- Added more tests.

## 1.6.3 (2026-06-22)

- Improved `get_implied_vol` function in black_scholes.py for performance
- Improved `_compute_expected_returns_bs` function in support.py to consider the contribution of tails in the log normal distribution of prices
- Added `calculations` attribute to `Inputs` in models.py to define the calculations to be performed for a strategy
- Improved `get_nonbusiness_days` in utils.py for performance
- Improved `get_bs_info` in black_scholes.py for performance

## 1.6.0 (2026-05-31)

- Removed option price rounding in black_scholes.py
- Refactored tests for clarity

## 1.5.1 (2025-12-24)

- Added the calculation of the probability of an option ever getting ITM before expiration (see function `get_probability_of_touch` in black_scholes.py and the corresponding fields in models.py)
- Updated documentation

## 1.5.0 (2025-12-14)

- Changed `get_pop` to compute the expected profit and expected loss of a strategy with the Black-Scholes model by calling a new function, `_compute_expected_returns_bs`.
- Updated docstrings
- Removed price_array.py (a better Monte Carlo implementation is coming soon)
- The `expected_return_above_target` and `expected_return_below_target` fields in `PoPOutputs`, in models.py, are no longer optional but floats with default value of 0.0
- The same for the `expected_profit` and `expected_loss` fields in `EngineData` and `Outputs`, both also in models.py
- Removed test_misc.py

## 1.4.3 (2025-04-14)

- Updated docstrings
- Added documentation with `pdoc`
- Changed __init__.py for compatibility with `pdoc` autodocumentation
- Removed `BaseLeg` from models.py
- Changed `StrategyType` to `StrategyLegType` in models.py for clarity
- Removed "normal" as an alias for "black-scholes" to avoid confusion with Bachelier model
- Updated Readme.md

## 1.4.2 (2025-01-25)

- Removed `expected_profit` and `expected_loss` calculation from `_get_pop_bs` in support.py; implementation was not correct, giving wrong results when compared with Monte Carlo simulations

## 1.4.1 (2025-01-04)

- Removed a small bug in `create_price_seq` in support.py
- Improved the algorithm in `get_profit_range` in support.py, then renamed to `_get_profit_range`
- Created a helper function `_get_sign_changes` in support.py, called by `get_profit_range`
- Removed the fields `probability_of_profit_from_mc`, `average_profit_from_mc` and `average_loss_from_mc` from `Outputs` in models.py
- Created the fields `expected_profit` and `expected_loss` in `Outputs` in models.py
- Created a class `PoPOutputs` in models.py containing fields returned by `get_pop` in support.py
- Removed Laplace form `get_pop` in support.py
- Improved `get_pop` in support.py to return a `PoPOutputs` object with more information
- Added naked calls as an example of strategy
- Created a custom type `FloatOrNdarray` that can contain a float or a numpy.ndarray in models.py
- Created the helper functions `_get_pop_bs` and `get_pop_array` in support.py

## 1.4.0 (2025-01-01)

- Changed the class name `DistributionInputs` to `TheoreticalModelInputs` in models.py, to be more descriptive
- Changed the class name `DistributionBlackScholesInputs` to `BlackScholesModelInputs` in models.py
- Changed the class name `DistributionLaplaceInputs` to `LaplaceInputs` in models.py
- Changed the class name `DistributionArrayInputs` to `ArrayInputs` in models.py
- Changed literal `Distribution` to `TheoreticalModel`
- Moved `create_price_samples` from support.py to a new module price_array.py and renamed it to `create_price_array`
- Commented a code snippet in engine.py where terminal stock prices are created using `create_price_samples`, to be removed in a next version
- Allowed a dictionary as input for `create_price_array` in price_array.py
- Allowed a dictionary as input for `get_pop` in support.py

## 1.3.5 (2024-12-28)

- Created a base class `DistributionInputs`
- Changed the name of `ProbabilityOfProfitInputs` in models.py (and everywhere in the code) to `DistributionBlackScholesInputs`, which inherits from `DistributionInputs`
- Removed the `source` field from `DistributionBlackScholesInputs`
- Modified interest_rate: float = Field(0.0, ge=0.0) in `DistributionBlackScholesInputs` in models.py
- Modified volatility: float = Field(gt=0.0) in `DistributionInputs` in models.py
- Modified years_to_maturity: float = Field(ge=0.0) in `DistributionInputs` in models.py
- Created a class `DistributionLaplaceInputs` in models.py, which inherits from `DistributionInputs`
- Changed `years_to_maturity` field in `DistributionInputs` to `years_to_target_date`
- Refactored `create_price_samples` in support.py
- Added __hash__ = object.__hash__ in `DistributionBlackScholesInputs` and `DistributionLaplaceInputs` in models.py to allow their use in `create_price_samples` in support.py with caching
- Updated tests to reflect those changes
- Removed a deprecated class, `StrategyEngine`, commented in a previous version
- Added a test for Laplace distribution
- Added a test for Calendar Spread

## 1.3.4 (2024-12-20)

- Deleted `OptionInfo` class in models.py, because it is not necessary
- Deleted `return_in_the_domain_ratio` in `Outputs` in models.py
- Deleted `Country` in models.py, because it is not necessary
- Deleted source: Literal["array"] = "array" in `ProbabilityOfProfitArrayInputs` class in models.py, because it is not necessary
- Strike prices in black_scholes.py functions now can be provided also as numpy arrays and those functions return numpy arrays
- `BlackScholesInfo` fields in models.py now can be both float and numpy arrays
- Split `get_d1_d2` function in black_scholes.py into two functions, `get_d1` and `get_d2`
- Added the field `business_days_in_year` in `Inputs` class in models.py to allow market-dependent customization; also changed in engine.py
- Added Greek Rho calculation to black-scholes.py
- Added `call_rho` and `put_rho` fields to `BlackScholesInfo` in models.py
- Added `rho` field to `EngineData` in models.py
- Added `rho` field to `Outputs` in models.py
- Added `rho` data field in engine.py
- Added a `seed` argument to `create_price_samples` in support.py to make the generation of price samples deterministic
- Changed `array_prices` field to simply `array` in `Inputs` in models.py
- Changed and commented some tests in test_core.py

## 1.3.3 (2024-12-18)

- Updated docstrings to comply with reStructuredText (RST) standards
- Changed the `country` argument in `get_nonbusiness_days` in utils.py to accept a string
- Changed the `data` argument in `get_pl` and `pl_to_csv` in utils.py to accept an `Outputs` object instead of `EngineData`
- Commented 'source: Literal["array"] = "array"' in `ProbabilityOfProfitArrayInputs` class in models.py, because `source` is not necessary
- Commented `OptionInfo` class in models.py, because it is not used anywhere
- Commented `return_in_the_domain_ratio` in `Outputs` in models.py, because it is not necessary
- Commented `Country` in models.py, because it is not necessary
- Changed country: Country = "US" to country: str = "US" in models.py

## 1.3.2 (2024-11-30)

- Changed Laplace distribution implementation in `create_price_samples` and `get_pop` functions in support.py

## 1.3.1 (2024-09-27)

- discriminator="type" removed from strategy: list[StrategyLeg] = Field(..., min_length=1) in models.py, since
it was causing errors in new Pydantic versions.
- Changed `StotckStrategy` and `OptionStrategy` to `Stock` and `Option` in models.py, respectively.
- Changed `BaseStrategy` to `BaseLeg` in models.py
- Changed `Strategy` to `StrategyLeg` in models.py
- Removed `premium` field from `Stock` in models.py
- Moved `n` field to `BaseLeg` in models.py

## 1.3.0 (2024-09-13)

- Remove the deprecated `StrategyEngine` class (it remains commented in the code).
- Update the README.md file to reflect the current state of the library

## 1.2.1 (2024-06-03)

- Add 1 to `time_to_target` and `time_to_maturity` in `engine.py` to consider the target and expiration dates as  trading days in the calculations
- Change Jupyter notebooks in the `examples` directory to utilize the `run_strategy()` function for performing options strategy calculations, instead of using the `StrategyEngine` class (deprecated) 
- Correct the PoP Calculator notebook
- Change the name of variable `project_target_ranges` in `models.py` and `engine.py` to `profit_target_ranges`

## 1.2.0 (2024-03-31)

- Add functions to run engine

## 1.1.0 (2024-03-24)

- Refactor the engine's `run` method for readability
- Accept dictionary of inputs to `StratgyEngine` init

## 1.0.1 (2024-03-18)

- Refactor __holidays__.py to a utils function using the `holiday` library

## 1.0.0 (2024-03-11)

**BREAKING CHANGES**:
- Renamed strategy.py to engine.py and `Strategy` to `StrategyEngine`
- Using pydantic for input validation into `StrategyEngine`
- Outputs are now also a Pydantic model
- Delete `use_dates`, as Pydantic will handle either using dates or `days_to_target`
- Renamed functions to be PEP8 compliant, i.e. instead of `getPoP`, now is `get_pop`
- Deleted options_chain.py module

## 0.1.7 (2023-07-04)

- Initial commit with strategy engine and examples
