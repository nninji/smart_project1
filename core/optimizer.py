import pyomo.environ as pyo
import pandas as pd

def solve_app_model(demand, W_0=80, I_0=1000, I_6_min=500, cost_params=None, capa_params=None, type_mp="LP"):
    """
    원예장비 제조업체의 총괄생산계획 수립
    """
    if cost_params is None:
        cost_params = {'hire': 300, 'fire': 500, 'overtime': 6, 'sub': 30, 'inv': 2, 'short': 5, 'prod': 10} 
    
    if capa_params is None:
        capa_params = {'wage': 4, 'work_days': 20, 'work_hours': 8, 'std_time': 4, 'max_ot': 10} 

    TH = len(demand)
    m = pyo.ConcreteModel()
    m.T_0 = pyo.RangeSet(0, TH)
    m.T = pyo.RangeSet(1, TH)

    domain_type = pyo.NonNegativeIntegers if "IP" in type_mp else pyo.NonNegativeReals 

    m.W = pyo.Var(m.T_0, domain=domain_type, bounds=(0, None))  
    m.H = pyo.Var(m.T, domain=domain_type, bounds=(0, None))    
    m.L = pyo.Var(m.T, domain=domain_type, bounds=(0, None))    
    m.P = pyo.Var(m.T, domain=domain_type, bounds=(0, None))    
    m.I = pyo.Var(m.T_0, domain=domain_type, bounds=(0, None))  
    m.S = pyo.Var(m.T_0, domain=domain_type, bounds=(0, None))  
    m.C = pyo.Var(m.T, domain=domain_type, bounds=(0, None))    
    m.O = pyo.Var(m.T, domain=domain_type, bounds=(0, None))    

    prod_rate = 1 / capa_params['std_time']
    reg_prod_per_worker = prod_rate * capa_params['work_hours'] * capa_params['work_days']
    monthly_wage_per_worker = capa_params['wage'] * capa_params['work_hours'] * capa_params['work_days']

    def obj_rule(m):
        return sum(
            monthly_wage_per_worker * m.W[t] + cost_params['overtime'] * m.O[t] + 
            cost_params['hire'] * m.H[t] + cost_params['fire'] * m.L[t] + 
            cost_params['inv'] * m.I[t] + cost_params['short'] * m.S[t] + 
            cost_params['prod'] * m.P[t] + cost_params['sub'] * m.C[t] for t in m.T
        )
    m.Cost = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    m.labor = pyo.Constraint(m.T, rule=lambda m, t: m.W[t] == m.W[t-1] + m.H[t] - m.L[t])
    m.capacity = pyo.Constraint(m.T, rule=lambda m, t: m.P[t] <= reg_prod_per_worker * m.W[t] + prod_rate * m.O[t])
    m.inventory = pyo.Constraint(m.T, rule=lambda m, t: m.I[t] == m.I[t-1] + m.P[t] + m.C[t] - demand[t-1] - m.S[t-1] + m.S[t])
    m.overtime = pyo.Constraint(m.T, rule=lambda m, t: m.O[t] <= capa_params['max_ot'] * m.W[t])

    m.W[0].fix(W_0)
    m.I[0].fix(I_0)
    m.S[0].fix(0)
    m.final_I = pyo.Constraint(expr=m.I[TH] >= I_6_min)
    m.final_S = pyo.Constraint(expr=m.S[TH] == 0)

    # 웹 서버를 위한 순정 솔버 설정
    solver = pyo.SolverFactory('glpk')
    results = solver.solve(m, tee=False)

    data = []
    for t in m.T:
        w_val, o_val, p_val = pyo.value(m.W[t]), pyo.value(m.O[t]), pyo.value(m.P[t])
        max_p = reg_prod_per_worker * w_val + prod_rate * o_val
        data.append({
            '월(Month)': t, '수요(D)': demand[t-1], '작업자(W)': w_val, '고용(H)': pyo.value(m.H[t]),
            '해고(L)': pyo.value(m.L[t]), '정규생산(P)': p_val, '외주생산(C)': pyo.value(m.C[t]),
            '초과근무(O)': o_val, '기말재고(I)': pyo.value(m.I[t]), '부족재고(S)': pyo.value(m.S[t]),
            '가동률(%)': round(p_val / max_p * 100, 1) if max_p > 0 else 0
        })
    return m, pd.DataFrame(data)
