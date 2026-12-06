# Test Suite Documentation

## Quick Start

```bash
# Run all tests
./run_test_suite.sh

# Run specific category
pytest tests/ -v -m "unit"
```

## Test Structure

- **`test_framework/`** - Comprehensive test framework
  - `test_infrastructure.py` - Shared fixtures and utilities
  - `test_orchestrator_e2e.py` - End-to-end pipeline tests
  - `test_safety_mechanisms.py` - Safety feature tests
  - `test_edge_cases.py` - Boundary condition tests
  - `test_performance.py` - Load and stress tests

- **`test_*.py`** - Component-specific tests
  - `test_data_agent.py` - Data agent tests
  - `test_strategy_agent.py` - Strategy agent tests
  - `test_execution_agent.py` - Execution agent tests
  - `test_critical_fixes.py` - Critical fixes validation

## Test Categories

1. **Unit Tests** (`@pytest.mark.unit`) - Fast, isolated
2. **Integration Tests** (`@pytest.mark.integration`) - Component interactions
3. **E2E Tests** - Full pipeline testing
4. **Edge Cases** - Boundary conditions
5. **Safety Tests** - Risk management validation

See `TESTING_FRAMEWORK.md` for complete documentation.
