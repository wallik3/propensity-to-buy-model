"""Post 2 trigger chart: lift on mutual fund buying by months after each detected trigger (method of notebook 02)."""
import sys, warnings; sys.path.insert(0, "src"); warnings.filterwarnings("ignore")
from ptb.data import GeneratorConfig, generate
from ptb.features.common import Calendar, to_matrix
from ptb.features.triggers import detect_triggers
bank = generate(GeneratorConfig(n_customers=5000, n_months=24, seed=42))
cal = Calendar.from_customers(bank.customers, bank.config.start, bank.config.n_months)
det = detect_triggers(bank.customers, bank.transactions, cal)['detected']
pu = bank.purchases; ci = cal.customer_index(pu.customer_id); mi = cal.month_index(pu.purchase_date)
for line, typ in [('investment', 'policy_maturity'), ('investment', 'bonus'), ('investment', 'salary_raise')]:
    s = (pu.product_line == line).to_numpy(); buy = to_matrix(ci[s], mi[s], 1.0, cal.n, cal.m) > 0
    d = det[typ]
    print(typ, [round(buy[:, k:][d[:, :cal.m - k]].mean() / buy[:, k:][~d[:, :cal.m - k]].mean(), 2) for k in range(4)])
