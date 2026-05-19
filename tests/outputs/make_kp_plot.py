import traceback
try:
    from pathlib import Path
    import warnings
    warnings.filterwarnings('ignore')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    import matplotlib.dates as mdates
    import spaceweather as sw
    out = Path(r'C:\Users\kelar\Documents\Works\毕业论文\decay_analyzer\tests\outputs')
    out.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp('2003-10-01 00:00:00')
    end = pd.Timestamp('2003-12-01 23:00:00')
    df = sw.ap_kp_3h()
    sub = df.loc[(df.index >= start) & (df.index <= end), ['Ap', 'Kp']].copy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax1.plot(sub.index, sub['Ap'], color='red', lw=1.4)
    ax2.bar(sub.index, sub['Kp'], width=0.09, color='#1f77b4', edgecolor='#1f77b4')
    out_png = out / 'kp_ap_2003_10_01_to_12_01.png'
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(out_png)
except Exception:
    traceback.print_exc()
    raise
