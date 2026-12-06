# Comprehensive Testing Framework

**Automated testing framework for the trading system with CI/CD integration.**

---

## Overview

This testing framework provides comprehensive test coverage for:
- ✅ Unit tests (fast, isolated components)
- ✅ Integration tests (component interactions)
- ✅ End-to-end tests (full pipeline)
- ✅ Edge case tests (boundary conditions, error handling)
- ✅ Safety mechanism tests (circuit breakers, risk limits)
- ✅ Performance tests (load, stress)

**CI/CD Integration:** All tests run automatically on every pull request and merge to main branch.

---

## Test Structure

```
tests/
├── __init__.py
├── conftest.py                    # Shared pytest fixtures
├── test_framework/
│   ├── __init__.py
│   ├── test_infrastructure.py     # Test fixtures and utilities
│   ├── test_orchestrator_e2e.py   # End-to-end orchestrator tests
│   ├── test_safety_mechanisms.py  # Safety feature tests
│   └── test_edge_cases.py         # Edge case tests
├── test_*.py                      # Existing agent/component tests
└── test_critical_fixes.py         # Critical fixes validation
```

---

## Test Categories

### 1. Unit Tests (`@pytest.mark.unit`)

**Purpose:** Test individual components in isolation

**Coverage:**
- ✅ All agents (Data, Strategy, Quant, Risk, Execution, Audit)
- ✅ All strategies (13 strategies)
- ✅ Position sizing calculations
- ✅ Order tracking
- ✅ Circuit breaker
- ✅ Market regime agent
- ✅ Database operations

**Run:**
```bash
pytest tests/ -v -m "unit"
```

**Examples:**
- Test strategy signal generation
- Test position size calculation
- Test order cooldown logic
- Test circuit breaker state transitions

---

### 2. Integration Tests (`@pytest.mark.integration`)

**Purpose:** Test component interactions

**Coverage:**
- ✅ Agent pipeline (Data → Strategy → Quant → Risk → Execution)
- ✅ Signal validation pipeline
- ✅ Tier exposure tracking with position sizing
- ✅ Position manager with stop-loss calculation
- ✅ Database persistence

**Run:**
```bash
pytest tests/ -v -m "integration"
```

**Examples:**
- Test signal flow through multiple agents
- Test tier exposure reservation → position sizing → execution
- Test position manager checking stops with real position data

---

### 3. End-to-End Tests (`@pytest.mark.integration`)

**Purpose:** Test complete trading pipeline

**Coverage:**
- ✅ Full orchestrator iteration
- ✅ Emergency stop blocking trading
- ✅ Circuit breaker opening on failures
- ✅ Account health check blocking trading
- ✅ Multiple safety checks working together

**Run:**
```bash
pytest tests/test_framework/test_orchestrator_e2e.py -v
```

**Examples:**
- Test complete pipeline from data fetch to execution
- Test emergency stop file blocks all trading
- Test circuit breaker opens after failures

---

### 4. Edge Case Tests (`test_edge_cases.py`)

**Purpose:** Test unusual scenarios and boundary conditions

**Coverage:**
- ✅ Empty/malformed market data
- ✅ Zero account value
- ✅ Extremely expensive stocks
- ✅ Negative prices (should never happen)
- ✅ Insufficient data for strategies
- ✅ Multiple signals for same symbol
- ✅ Zero quantity orders

**Run:**
```bash
pytest tests/test_framework/test_edge_cases.py -v
```

**Examples:**
- Test handling of empty market data
- Test position sizing with $0 account
- Test regime evaluation with insufficient SPY data

---

### 5. Safety Mechanism Tests (`test_safety_mechanisms.py`)

**Purpose:** Validate all safety features work correctly

**Coverage:**
- ✅ Order tracker cooldown and daily limits
- ✅ Circuit breaker opening/closing
- ✅ Risk limit enforcement
- ✅ Emergency stop mechanism
- ✅ Position manager stop-loss triggers
- ✅ Multiple safety checks integration

**Run:**
```bash
pytest tests/test_framework/test_safety_mechanisms.py -v
```

**Examples:**
- Test cooldown prevents duplicate orders
- Test daily limit enforcement
- Test circuit breaker opens on equity drop
- Test emergency stop file blocks trading

---

### 6. Critical Fixes Tests (`test_critical_fixes.py`)

**Purpose:** Validate all 7 critical fixes are working

**Coverage:**
- ✅ Problem 1: Deterministic validation pipeline
- ✅ Problem 2: Atomic tier exposure locking
- ✅ Problem 3: Live account value usage
- ✅ Problem 4: Tier allocation validation
- ✅ Problem 5: Scanner diversity enforcement
- ✅ Problem 6: Fractional share validation
- ✅ Problem 7: Structured decision logging

**Run:**
```bash
pytest tests/test_critical_fixes.py -v
```

---

## Running Tests

### Run All Tests

```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=. --cov-report=html
```

### Run by Category

```bash
# Unit tests only
pytest tests/ -v -m "unit"

# Integration tests only
pytest tests/ -v -m "integration"

# Skip API tests (for CI without API keys)
pytest tests/ -v -m "integration and not api"
```

### Run Specific Test Files

```bash
# Orchestrator E2E tests
pytest tests/test_framework/test_orchestrator_e2e.py -v

# Safety mechanism tests
pytest tests/test_framework/test_safety_mechanisms.py -v

# Edge case tests
pytest tests/test_framework/test_edge_cases.py -v
```

### Run with Coverage

```bash
# Generate coverage report
pytest tests/ -v --cov=. --cov-report=term-missing --cov-report=html

# View HTML report
open htmlcov/index.html
```

---

## CI/CD Integration

### GitHub Actions Workflow (`.github/workflows/test.yml`)

**Triggers:**
- Push to `main` or `develop` branches
- Pull requests to `main` or `develop`

**Test Matrix:**
- Python 3.11
- Python 3.12

**Jobs:**

1. **Test Job**
   - Runs unit tests
   - Runs integration tests (no API)
   - Runs critical fixes tests
   - Runs edge case tests
   - Runs safety mechanism tests
   - Generates coverage reports
   - Uploads to Codecov

2. **Lint Job**
   - Runs flake8
   - Checks code formatting (black)
   - Checks import ordering (isort)

3. **Security Job**
   - Runs Bandit security scanner
   - Checks dependencies for vulnerabilities (safety)

**Status Badge:**
Add to README.md:
```markdown
![Tests](https://github.com/yourusername/trading-system/workflows/Test%20Suite/badge.svg)
```

---

## Test Fixtures

### Available Fixtures (`test_infrastructure.py`)

```python
@pytest.fixture
def mock_config():
    """Mock AppConfig for testing"""
    
@pytest.fixture
def sample_market_data():
    """Create sample market data (trending/sideways/down)"""
    
@pytest.fixture
def sample_signals():
    """Create sample trading signals"""
    
@pytest.fixture
def mock_execution_agent():
    """Mock execution agent with account/positions"""
    
@pytest.fixture
def mock_data_agent():
    """Mock data agent"""
    
@pytest.fixture
def market_data_provider():
    """Provider for creating test market data"""
```

### Usage Example

```python
def test_strategy_with_data(sample_market_data):
    data = sample_market_data('AAPL', num_bars=252, trend='up')
    strategy = TrendFollowing()
    signal = strategy.generate_signal(data)
    assert signal in [SignalAction.BUY, SignalAction.SELL, SignalAction.HOLD]
```

---

## Writing New Tests

### Unit Test Template

```python
@pytest.mark.unit
class TestMyComponent:
    """Test MyComponent."""
    
    def test_basic_functionality(self, mock_config):
        """Test basic functionality."""
        component = MyComponent(config=mock_config)
        result = component.process(input_data)
        assert result is not None
    
    def test_edge_case(self):
        """Test edge case."""
        # Test unusual scenario
        pass
```

### Integration Test Template

```python
@pytest.mark.integration
class TestComponentIntegration:
    """Test component integration."""
    
    def test_components_work_together(self, mock_config, sample_market_data):
        """Test that components work together."""
        # Setup
        component1 = Component1(config=mock_config)
        component2 = Component2(config=mock_config)
        
        # Execute
        result1 = component1.process(sample_market_data('AAPL'))
        result2 = component2.process(result1)
        
        # Assert
        assert result2 is not None
```

---

## Test Coverage Goals

### Current Coverage Targets

- **Unit Tests:** 80%+ coverage
- **Integration Tests:** All critical paths
- **Edge Cases:** All boundary conditions
- **Safety Mechanisms:** 100% coverage

### Coverage Report

```bash
# Generate coverage report
pytest tests/ --cov=. --cov-report=html

# View missing lines
pytest tests/ --cov=. --cov-report=term-missing
```

---

## Mocking Guidelines

### When to Mock

1. **External APIs:** Always mock Alpaca, LLM providers
2. **Time-dependent logic:** Mock datetime for deterministic tests
3. **File system:** Mock file operations
4. **Random data:** Use fixed seeds for reproducibility

### Mock Examples

```python
# Mock Alpaca API
with patch('agents.execution_agent.TradingClient') as MockClient:
    mock_client = MockClient.return_value
    mock_client.get_account.return_value = Mock(equity=100000.0)
    # Test code

# Mock datetime
with patch('core.order_tracker.datetime') as mock_dt:
    mock_dt.now.return_value = datetime(2025, 1, 1, 12, 0, 0)
    # Test code

# Mock file system
with patch('pathlib.Path.exists', return_value=True):
    # Test code
```

---

## Performance Testing

### Load Tests (Future)

```python
@pytest.mark.slow
class TestPerformance:
    """Performance tests."""
    
    def test_pipeline_performance(self):
        """Test pipeline handles high volume."""
        # Test with 100 symbols
        pass
    
    def test_position_manager_performance(self):
        """Test position manager with many positions."""
        # Test with 50 open positions
        pass
```

---

## Test Maintenance

### Adding Tests for New Features

1. **Write unit tests first** - Test component in isolation
2. **Write integration tests** - Test component interactions
3. **Add edge case tests** - Test boundary conditions
4. **Update this document** - Document new test categories

### Test Naming Conventions

- **Files:** `test_*.py`
- **Classes:** `Test*`
- **Methods:** `test_*`
- **Descriptive names:** `test_cooldown_prevents_duplicate_orders`

---

## Troubleshooting

### Tests Failing Locally

```bash
# Clear pytest cache
pytest --cache-clear

# Run with verbose output
pytest tests/ -vv

# Run specific test
pytest tests/test_framework/test_safety_mechanisms.py::TestOrderTracker::test_cooldown_prevents_duplicate_orders -vv
```

### Tests Failing in CI

1. **Check environment variables** - CI uses test values
2. **Check Python version** - CI tests multiple versions
3. **Check mock setup** - Some tests require specific mocks
4. **Check test isolation** - Tests should not depend on each other

---

## Test Checklist

Before submitting PR, verify:

- [ ] All unit tests pass
- [ ] All integration tests pass (without API keys)
- [ ] Critical fixes tests pass
- [ ] Edge case tests pass
- [ ] Safety mechanism tests pass
- [ ] New code has test coverage
- [ ] Test names are descriptive
- [ ] Tests use appropriate markers (`@pytest.mark.unit`, etc.)
- [ ] Tests are isolated (don't depend on execution order)

---

## Future Enhancements

- [ ] Property-based testing (Hypothesis)
- [ ] Fuzz testing for input validation
- [ ] Stress testing for high-volume scenarios
- [ ] Load testing for API rate limits
- [ ] Chaos engineering (simulate failures)
- [ ] Visual regression testing (for dashboard)

---

## Status

✅ **Framework Created**
- Test infrastructure (`test_infrastructure.py`)
- E2E tests (`test_orchestrator_e2e.py`)
- Safety tests (`test_safety_mechanisms.py`)
- Edge case tests (`test_edge_cases.py`)
- CI/CD workflow (`.github/workflows/test.yml`)

✅ **CI/CD Ready**
- GitHub Actions workflow configured
- Runs on every PR
- Coverage reporting
- Linting and security scanning

---

**Last Updated:** 2025-01-06
