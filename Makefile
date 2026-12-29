CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -pedantic
HEADERS = $(wildcard src/*/*.hpp)
build/market: src/environment/market.cpp $(HEADERS)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@
build/unit: tests/unit.cpp $(HEADERS)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@
test: build/market build/unit
	build/unit
	python -m pytest -q tests

.PHONY: test evaluate check-results
WORKERS ?= 12
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
export MPLBACKEND := Agg

evaluate: test
	python -m experiments.five --workers $(WORKERS)
	$(MAKE) check-results

check-results:
	python -m experiments.audit_five
	python -m experiments.report_five

build/market_ewa: src/environment/market.cpp $(HEADERS)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@
build/ewa_unit: tests/ewa_unit.cpp $(HEADERS)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@
.PHONY: test-ewa
test-ewa: build/market_ewa build/ewa_unit test
	build/ewa_unit

.PHONY: ewa ewa-audit ewa-tables
EWA_WORKERS ?= 6
export NUMPY_MADVISE_HUGEPAGE := 0
export ARROW_DEFAULT_MEMORY_POOL := system
export MALLOC_ARENA_MAX := 2
ewa: test-ewa
	python -m experiments.ewa all --workers $(EWA_WORKERS)
	$(MAKE) ewa-audit
	$(MAKE) ewa-tables

ewa-audit:
	python -m experiments.audit_ewa --workers $(EWA_WORKERS)
ewa-tables:
	python -m experiments.report_ewa
	python -m experiments.plot_ewa

.PHONY: demo verify test-arena check
demo:
	python examples/public_auction.py

verify:
	python tools/check_results.py

test-arena:
	python -m unittest discover -s examples -p 'test_*.py'
	cd coupled && PYTHONPATH=benchmark_v2:.:$$PYTHONPATH python -m pytest -q \
		arena_v1/test_exact.py arena_v5/recent/test_fp.py arena_v5/recent/test_pricing.py \
		arena_v6/test_rights.py arena_v6/half_market/test_four_fp.py \
		arena_v8/test_policy.py arena_v8/test_power.py arena_v82/test_opportunity.py \
		arena_v82/test_prices.py experiment_a/test_a.py -k 'not smoke_first_divergence'
check: test-ewa test-arena verify
