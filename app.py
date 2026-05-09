import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from core.optimizer import solve_app_model
import datetime

# 1. 페이지 설정 및 초기화
st.set_page_config(page_title="원예장비 제조업체의 총괄생산계획", layout="wide")

st.title("원예장비 제조업체의 총괄생산계획")
st.markdown("💡 수요와 파라미터를 변경하여, 새로운 총괄생산계획을 수립해 보세요.")

# Session State 초기화
if 'scenarios' not in st.session_state: st.session_state.scenarios = [] 
if 'current_results' not in st.session_state: st.session_state.current_results = None 
if 'current_scenario_name' not in st.session_state: st.session_state.current_scenario_name = "실시간 최적화 결과"
if 'pareto_history' not in st.session_state: st.session_state.pareto_history = [] 
if 'chat_messages' not in st.session_state: 
    st.session_state.chat_messages = [
        {"role": "assistant", "content": "궁금한 점이 있으신가요?"}
    ]

# 2. 사이드바 제어판
with st.sidebar:
    st.header("⚙️ 설정")
    
    st.subheader("알고리즘 설정")
    opt_type = st.radio("최적화 모델 유형", ["IP (정수계획법)", "LP (선형계획법)"])
    st.info("IP는 인원수를 정수로 도출하며, LP는 소수점 단위로 근사치를 계산합니다.")

    st.divider()
    st.subheader("기간 및 수요 설정")
    planning_horizon = st.slider("계획 기간 (Month)", min_value=3, max_value=12, value=6)
    
    uploaded_file = st.file_uploader("과거 판매 데이터 업로드 (CSV)", type=['csv'])
    if uploaded_file is not None:
        df_history = pd.read_csv(uploaded_file)
        X = np.arange(len(df_history)).reshape(-1, 1)
        y = df_history['sales'].values
        ml_model = LinearRegression().fit(X, y)
        future_X = np.arange(len(df_history), len(df_history) + planning_horizon).reshape(-1, 1)
        predictions = ml_model.predict(future_X).astype(int)
        st.success(f"✅ {planning_horizon}개월 ML 예측 완료")
        demand = [st.number_input(f"{i+1}월 수요 (개)", value=int(predictions[i])) for i in range(planning_horizon)]
    else:
        st.info("과거 데이터를 업로드하면 ML 예측이 활성화됩니다.")
        default_demands = [1600, 3000, 3200, 3800, 2200, 2200, 6500, 2300, 2500, 3000, 3500, 4000]
        demand = [st.number_input(f"{i+1}월 수요 (개)", value=default_demands[i]) for i in range(planning_horizon)]

    st.divider()
    st.subheader("비용 및 JIT 설정")
    selling_price = st.number_input("판매단가 (천원/개)", value=40)
    col_w, col_i = st.columns(2)
    with col_w: w_0 = st.number_input("초기 작업자 수 (명)", value=80)
    with col_i: i_0 = st.number_input("기초 재고량 (개)", value=1000)
    safety_stock = st.number_input("기말 안전재고 목표 (개)", value=500)
    max_stock = st.number_input("최대재고 상한 (개)", value=1500)
    
    cost_params = {
        'hire': st.slider("고용비용 (천원)", 100, 1000, 300),
        'fire': st.slider("해고비용 (천원)", 200, 1000, 500),
        'overtime': st.slider("야근단가 (천원)", 1, 30, 6),
        'sub': st.slider("외주단가 (천원)", 10, 150, 30),
        'inv': st.number_input("재고유지비 (천원/개)", value=2),
        'short': st.number_input("부족재고비용 (천원/개)", value=5),
        'prod': st.number_input("정규생산단가 (천원/개)", value=10)
    }
    
    st.divider()
    st.subheader("생산성 및 노무 설정")
    capa_params = {
        'wage': st.number_input("정규임금 (천원/시간)", value=4),
        'work_days': st.number_input("월 작업일수 (일)", value=20),
        'work_hours': st.number_input("1일 작업시간 (시간)", value=8),
        'std_time': st.number_input("표준 작업시간 (시간/개)", value=4),
        'max_ot': st.number_input("최대 초과근무 (시간/인/월)", value=10)
    }

    st.divider()
    st.subheader("ESG 탄소 배출 계수")
    carbon_coeffs = {
        'prod': st.slider("정규 생산 배출 (kg/u)", 0.1, 2.0, 0.5),
        'overtime': st.slider("야근 생산 배출 (kg/u)", 0.1, 2.0, 0.8),
        'sub': st.slider("외주 생산 배출 (kg/u)", 0.5, 3.0, 1.2)
    }

# 3. 통합 최적화 엔진 실행
if st.button("총괄생산계획 수립", use_container_width=True):
    with st.spinner('다차원 최적 전략 산출 중...'):
        model_type = "IP" if "IP" in opt_type else "LP"
        model, df_res = solve_app_model(demand, W_0=w_0, I_0=i_0, I_6_min=safety_stock, cost_params=cost_params, capa_params=capa_params, type_mp=model_type)
        
        df_res['야근생산량'] = df_res['초과근무(O)'] * (1/capa_params['std_time'])
        total_co2 = (df_res['정규생산(P)'] * carbon_coeffs['prod']).sum() + \
                    (df_res['야근생산량'] * carbon_coeffs['overtime']).sum() + \
                    (df_res['외주생산(C)'] * carbon_coeffs['sub']).sum()
        
        st.session_state.current_results = {
            'df': df_res, 'total_cost': model.Cost(), 'total_co2': total_co2,
            'params': cost_params.copy(), 'capa_params': capa_params.copy(),
            'demand': demand, 'selling_price': selling_price, 'model_type': model_type,
            'safety': safety_stock, 'w_0': w_0, 'i_0': i_0
        }
        st.session_state.current_scenario_name = f"실시간 최적화 결과 ({model_type})"

# 4. 결과 출력 섹션 (5개 탭)
if st.session_state.current_results:
    res = st.session_state.current_results
    df = res['df'].copy()
    total_demand = sum(res['demand'])
    service_level = ((total_demand - df['부족재고(S)'].sum()) / total_demand) * 100 if total_demand > 0 else 100
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["최적 운영 계획", "리스크 및 ESG 분석", "시나리오 비교분석", "결과 리포트", "AI 어시스턴트"])
    
    with tab1:
        total_revenue = total_demand * res['selling_price']
        estimated_profit = total_revenue - res['total_cost']
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("예상 영업이익", f"{estimated_profit:,.0f} 천원")
        c2.metric("총 예상 매출액", f"{total_revenue:,.0f} 천원")
        c3.metric("총 예상 비용", f"{res['total_cost']:,.0f} 천원")
        c4.metric("서비스 수준", f"{service_level:.1f}%")
        c5.metric("탄소 배출량", f"{res['total_co2']:,.0f} kg")

        fig = go.Figure()
        fig.add_trace(go.Bar(x=df['월(Month)'], y=df['정규생산(P)'], name='정규생산(P)', marker_color='#3498db'))
        fig.add_trace(go.Bar(x=df['월(Month)'], y=df['외주생산(C)'], name='외주생산(C)', marker_color='#f1c40f'))
        fig.add_trace(go.Scatter(x=df['월(Month)'], y=df['수요(D)'], name='수요(D)', line=dict(color='#e74c3c', width=3)))
        fig.add_trace(go.Scatter(x=df['월(Month)'], y=df['기말재고(I)'], name='기말재고(I)', line=dict(color='#2ecc71', dash='dot')))
        fig.update_layout(title="월별 통합 생산 및 재고 흐름", barmode='stack', template='plotly_white')
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("📄 세부 데이터 시트 보기"): st.dataframe(df, use_container_width=True)

    with tab2:
        col_radar, col_heat = st.columns(2)
        with col_radar:
            categories = ['비용효율','서비스','인력안정','재고건전','ESG']
            stability = 100 - min(100, (df['고용(H)'].sum() + df['해고(L)'].sum()) * 5)
            esg_score = 100 - min(100, (res['total_co2'] / (total_demand * 1.5)) * 100)
            fig_radar = go.Figure(data=go.Scatterpolar(r=[85, service_level, stability, 90, esg_score], theta=categories, fill='toself', marker_color='#27ae60'))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), title="계획 균형도 분석 (Radar)")
            st.plotly_chart(fig_radar, use_container_width=True)

        with col_heat:
            fig_heat = go.Figure(data=go.Heatmap(z=df['가동률(%)'].values.reshape(1,-1), x=df['월(Month)'], y=['가동률'], colorscale='RdYlGn', reversescale=True, zmin=70, zmax=100, text=[df['가동률(%)'].astype(str) + '%'], texttemplate="%{text}"))
            fig_heat.update_layout(title="월별 가동률 히트맵 (Heatmap)", height=250, yaxis=dict(visible=False))
            st.plotly_chart(fig_heat, use_container_width=True)

        st.divider()
        col_wf, col_sc = st.columns(2)
        with col_wf:
            c_base = (df['정규생산(P)'] * res['params']['prod']).sum()
            c_sub = (df['외주생산(C)'] * res['params']['sub']).sum()
            c_overtime = (df['초과근무(O)'] * res['params']['overtime']).sum()
            c_hr = (df['고용(H)'] * res['params']['hire'] + df['해고(L)'] * res['params']['fire']).sum()
            c_inv = (df['기말재고(I)'] * res['params']['inv']).sum()
            c_fixed = res['total_cost'] - (c_base + c_sub + c_overtime + c_hr + c_inv)
            y_values = [c_fixed, c_base, c_sub, c_overtime, c_hr, c_inv]
            fig_wf = go.Figure(go.Waterfall(x=["정규인건비(W)", "정규생산(P)", "외주생산(C)", "야근수당(O)", "인사변동(H/L)", "재고유지(I)", "총비용(Cost)"], measure=["relative", "relative", "relative", "relative", "relative", "relative", "total"], y=y_values + [0], text=[f"+{v:,.0f}" if v > 0 else "" for v in y_values] + [f"{res['total_cost']:,.0f}"], textposition="outside"))
            fig_wf.update_layout(title="비용 증감 요인 분석 (Waterfall)", yaxis_title="비용 (천원)", yaxis=dict(tickformat=","))
            st.plotly_chart(fig_wf, use_container_width=True)
            
        with col_sc:
            monthly_fixed = c_fixed / len(df)
            df['cum_cost'] = (monthly_fixed + df['정규생산(P)']*res['params']['prod'] + df['외주생산(C)']*res['params']['sub'] + df['초과근무(O)']*res['params']['overtime'] + df['고용(H)']*res['params']['hire'] + df['해고(L)']*res['params']['fire'] + df['기말재고(I)']*res['params']['inv']).cumsum()
            fig_sc = px.line(df, x='월(Month)', y='cum_cost', title="누적 현금 흐름 (S-Curve)", markers=True)
            st.plotly_chart(fig_sc, use_container_width=True)

        st.divider()
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.subheader("수요 리스크 시뮬레이션")
            vol = st.slider("수요 변동성(%)", 0, 30, 10)
            if st.button("🎲 시뮬레이션 가동"):
                mc = [solve_app_model([max(0, int(np.random.normal(d, d*vol/100))) for d in res['demand']], res['w_0'], res['i_0'], res['safety'], res['params'], res['capa_params'], res['model_type'])[0].Cost() for _ in range(20)]
                st.plotly_chart(go.Figure(data=[go.Histogram(x=mc, marker_color='#8e44ad')]), use_container_width=True)
        with m_col2:
            st.subheader("원가 민감도 분석")
            sens = {n: solve_app_model(res['demand'], res['w_0'], res['i_0'], res['safety'], {**res['params'], k: res['params'][k]*1.2}, res['capa_params'], res['model_type'])[0].Cost() - res['total_cost'] for k, n in [('sub','외주단가'), ('overtime','야근단가'), ('hire','고용비용'), ('fire','해고비용')]}
            fig_tor = go.Figure(go.Bar(x=list(sens.values()), y=list(sens.keys()), orientation='h', marker_color='#e67e22', text=[f"+{v:,.0f}" if v > 0 else "변동없음" for v in sens.values()], textposition='outside'))
            st.plotly_chart(fig_tor, use_container_width=True)

        st.divider()
        st.subheader("종합 운영 적절성 진단")
        max_util = df['가동률(%)'].max()
        out_ratio = (df['외주생산(C)'].sum() / total_demand) * 100 if total_demand > 0 else 0
        labor_var = df['고용(H)'].sum() + df['해고(L)'].sum()
        warnings = []
        if max_util >= 98: warnings.append(f"- **병목 위험:** 최고 가동률 {max_util:.1f}%로 설비 부하가 매우 높습니다.")
        if out_ratio >= 15: warnings.append(f"- **외주 의존:** 외주 비중 {out_ratio:.1f}%로 공급망 리스크가 감지됩니다.")
        if labor_var >= 30: warnings.append(f"- **인력 불안정:** 계획 기간 내 총 {labor_var}명의 인력 변동이 발생했습니다.")
        if not warnings: st.success("🟢 모든 운영 지표가 건전한 범위 내에 있습니다.")
        else: st.warning("\n".join(warnings))

    with tab3:
        st.subheader("시나리오 관리 및 파레토 비교 분석")
        c_sn, c_sv = st.columns([3, 1])
        with c_sn: s_name = st.text_input("시나리오 명칭", f"시나리오 {len(st.session_state.scenarios)+1}")
        with c_sv: 
            st.write(""); st.write("") 
            if st.button("💾 현재 결과 저장"):
                st.session_state.scenarios.append({"name": s_name, "data": res, "summary": {"시나리오명": s_name, "영업이익": int(estimated_profit), "총비용": int(res['total_cost']), "서비스수준": f"{service_level:.1f}%"}})
                st.success(f"'{s_name}' 저장 완료!")
        if st.session_state.scenarios:
            df_hist = pd.DataFrame([s['summary'] for s in st.session_state.scenarios])
            st.dataframe(df_hist, use_container_width=True)
        st.divider()
        if st.button("⚖️ 파레토 분석 가동"):
            pts = []
            for p in [0.1, 0.5, 1, 2, 5, 10]:
                m_p, d_p = solve_app_model(res['demand'], res['w_0'], res['i_0'], res['safety'], {**res['params'], 'short': p}, res['capa_params'], res['model_type'])
                sl_p = ((total_demand - d_p['부족재고(S)'].sum()) / total_demand) * 100
                pts.append({'SL': sl_p, 'Cost': m_p.Cost(), 'Scenario': s_name})
            st.session_state.pareto_history.append(pd.DataFrame(pts))
        if st.session_state.pareto_history:
            all_p = pd.concat(st.session_state.pareto_history)
            fig_p = px.line(all_p, x='SL', y='Cost', color='Scenario', markers=True, title="⚖️ 비용-서비스 Trade-off 비교")
            st.plotly_chart(fig_p, use_container_width=True)

    with tab4:
        st.subheader("결과 분석 리포트")
        report_txt = f"### 총괄생산계획 결과 요약\n- 영업이익: {estimated_profit:,.0f} 천원\n- 총 비용: {res['total_cost']:,.0f} 천원\n- 서비스 수준: {service_level:.1f}%"
        st.info(report_txt)
        st.download_button("📥 리포트 다운로드", report_txt, "SCM_Report.txt")

    with tab5:
        st.subheader("💬 AI Assistant")
        for msg in st.session_state.chat_messages: st.chat_message(msg["role"]).write(msg["content"])
        u_input = st.chat_input("질문을 입력하세요...")
        if u_input:
            st.session_state.chat_messages.append({"role": "user", "content": u_input})
            st.chat_message("user").write(u_input)
            ans = f"현재 분석 결과, 예상 영업이익은 {estimated_profit:,.0f}천원이며 서비스 수준은 {service_level:.1f}%입니다. "
            if "비용" in u_input: ans += f"특히 정규 생산비가 {c_base:,.0f}천원으로 가장 큽니다."
            elif "재고" in u_input: ans += f"목표 안전재고는 {res['safety']}개입니다."
            st.session_state.chat_messages.append({"role": "assistant", "content": ans})
            st.chat_message("assistant").write(ans)