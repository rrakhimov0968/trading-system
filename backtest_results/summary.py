import pandas as pd
import glob

print('=' * 100)
print('📊 COMPREHENSIVE BACKTEST RESULTS SUMMARY')
print('=' * 100)

files = glob.glob('*_results.csv')

for file in sorted(files):
    strategy_name = file.replace('_results.csv', '').replace('1767831075501_', '').replace('1767831075500_', '')
    
    df = pd.read_csv(file)
    
    total_symbols = len(df['symbol'].unique())
    passed = df['passed'].sum()
    pass_rate = (passed / total_symbols * 100) if total_symbols > 0 else 0
    
    avg_sharpe = df[df['passed'] == True]['sharpe_ratio'].mean() if passed > 0 else 0
    avg_return = df[df['passed'] == True]['total_return'].mean() if passed > 0 else 0
    avg_dd = df[df['passed'] == True]['max_drawdown'].mean() if passed > 0 else 0
    avg_winrate = df[df['passed'] == True]['win_rate'].mean() if passed > 0 else 0
    total_trades = df['total_trades'].sum()
    
    status = '✅' if pass_rate >= 50 else '⚠️' if pass_rate >= 30 else '❌'
    
    print(f'\n{strategy_name}:')
    print(f'  Pass Rate: {passed}/{total_symbols} ({pass_rate:.0f}%) {status}')
    print(f'  Avg Sharpe: {avg_sharpe:.2f}')
    print(f'  Avg Return: {avg_return:.2f}%')
    print(f'  Avg Max DD: {avg_dd:.2f}%')
    print(f'  Avg Win Rate: {avg_winrate:.1f}%')
    print(f'  Total Trades: {total_trades}')

print('\n' + '=' * 100)