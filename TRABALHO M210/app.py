import streamlit as st
import numpy as np
import pulp

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(page_title="Otimizador com Simplex Tableau", layout="wide", initial_sidebar_state="expanded")

# ---------------------------
# Custom CSS
# ---------------------------
CUSTOM_CSS = """
<style>
body, .stApp {
    background-color: #1b1e2b !important;
    color: #f2f2f2 !important;
    font-family: 'Segoe UI', sans-serif;
}

/* Fundo quadriculado */
.stApp {
    background-image:
        linear-gradient(rgba(255,255,255,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.04) 1px, transparent 1px);
    background-size: 32px 32px;
}

/* Faixa superior */
header, [data-testid="stHeader"] {
    background: #1b1e2b;
    border-top: 6px solid #b388ff;
}

/* Títulos */
h1 {
    font-size: 42px !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    margin-bottom: 0;
}
h1 span { color: #d9a6ab !important; }
h2, h3 { color: #ffffff !important; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #161822 !important;
    color: #ffffff !important;
    padding-top: 20px;
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #d9a6ab !important; }

/* Entradas */
.stTextInput > div > div input,
.stTextArea textarea {
    background: rgba(255,255,255,0.05) !important;
    color: #ffffff !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 6px !important;
}
.stTextArea textarea:hover,
.stTextInput > div > div input:hover {
    border-color: #b388ff !important;
}

/* Botões */
.stButton > button {
    background: #292c3c !important;
    border: 1px solid #b388ff !important;
    color: #ffffff !important;
    padding: 8px 20px;
    border-radius: 6px;
    transition: 0.2s;
}
.stButton > button:hover {
    background: #3d4160 !important;
    border-color: #d9a6ab !important;
    transform: scale(1.02);
}

</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------
# Helpers
# ---------------------------
def parse_vector(text):
    return np.array(list(map(float, text.strip().split(','))))

def parse_matrix(text):
    rows = [r.strip() for r in text.split(';') if r.strip()]
    return np.array([list(map(float, r.split(','))) for r in rows])

def solve_primal(c, A, b, signs):
    n = len(c)
    prob = pulp.LpProblem('Primal', pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i+1}", lowBound=0) for i in range(n)]

    prob += pulp.lpSum(c[i] * x[i] for i in range(n))
    for i in range(len(b)):
        expr = pulp.lpSum(A[i][j] * x[j] for j in range(n))
        name = f"R{i+1}"
        if signs[i] == "<=": prob += (expr <= b[i]), name
        elif signs[i] == ">=": prob += (expr >= b[i]), name
        else: prob += (expr == b[i]), name

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    xopt = np.array([v.value() for v in x], float)
    zopt = pulp.value(prob.objective)
    duals = np.array([prob.constraints[f"R{i+1}"].pi for i in range(len(b))], float)
    return xopt, zopt, duals

def check_viability(delta):
    d1, d2, d3 = delta
    v1 = 2*d1 - 0.5*d3 + 250
    v2 = -d1 + d2 + 350
    v3 = -d1 + 0.5*d3
    return (v1>=0, v2>=0, v3>=0, v1, v2, v3)

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.title("Entrada de dados")
with st.sidebar:
    c_input = st.text_input("LUCRO", "80,70,100,16")
    A_input = st.text_area("QUADRO 1", "1,1,1,4; 0,1,1,2; 3,2,4,0")
    b_input = st.text_input("LADO DIREITO", "250,600,500")
    signs_input = st.text_input("SINAIS", "<=,<=,<=")

    st.markdown("---")
    st.subheader("Condição de viabilidade 1")
    delta1_input = st.text_input("Dobrar o estoque de tábuas", "250,0,0")

    st.subheader("Condição de viabilidade 2")
    delta2_input = st.text_input("Reduzir os estoques em 10%", "-25,-60,-50")

# ---------------------------
# Header
# ---------------------------
col1, col2 = st.columns([1,1])
with col1:
    st.markdown("<h1>PROBLEMA: <span>FÁBRICA DE MÓVEIS</span></h1>", unsafe_allow_html=True)
with col2:
    st.markdown("<div style='text-align:right'>Desenvolvido por Lilyan Oliveira, 301GES e Felipe Inácio, 181GES</div>", unsafe_allow_html=True)

st.markdown("---")

# ---------------------------
# Execution
# ---------------------------
if st.button("▶ Executar Modelo e Viabilidades"):
    try:
        c = parse_vector(c_input)
        A = parse_matrix(A_input)
        bvec = parse_vector(b_input)
        signs = [s.strip() for s in signs_input.split(',')]

        xopt, zopt, y = solve_primal(c, A, bvec, signs)

        st.subheader("Valores ótimos")
        st.write("Recursos* =", xopt)
        st.write("Z* =", zopt)
        st.write("Preços-sombra =", y)

        # --- Viabilidade 1 ---
        delta1 = parse_vector(delta1_input)
        ok1, ok2, ok3, v1, v2, v3 = check_viability(delta1)

        st.subheader("Viabilidade 1")
        st.write(delta1)
        st.write(f"1) {v1:.3f} -> {'OK' if ok1 else 'FALHA'}")
        st.write(f"2) {v2:.3f} -> {'OK' if ok2 else 'FALHA'}")
        st.write(f"3) {v3:.3f} -> {'OK' if ok3 else 'FALHA'}")

        if ok1 and ok2 and ok3:
            b_new = bvec + delta1
            _, znew, _ = solve_primal(c, A, b_new, signs)
            st.success("Base mantida — alteração viável.")
            st.write("Novo lucro =", znew)
        else:
            st.error("Não é viável — alteraria a base ótima.")

        # --- Viabilidade 2 ---
        delta2 = parse_vector(delta2_input)
        ok1, ok2, ok3, v1, v2, v3 = check_viability(delta2)

        st.subheader("Viabilidade 2")
        st.write(delta2)
        st.write(f"1) {v1:.3f} -> {'OK' if ok1 else 'FALHA'}")
        st.write(f"2) {v2:.3f} -> {'OK' if ok2 else 'FALHA'}")
        st.write(f"3) {v3:.3f} -> {'OK' if ok3 else 'FALHA'}")

        if ok1 and ok2 and ok3:
            b_new2 = bvec + delta2
            _, znew2, _ = solve_primal(c, A, b_new2, signs)
            st.success("Base mantida — proposta viável.")
            st.write("Novo lucro =", znew2)
        else:
            st.error("Não é viável.")

    except Exception as e:
        st.exception(e)

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.markdown("<div style='font-size:12px;'>M210 - OTIMIZAÇÃO | 2025.2</div>", unsafe_allow_html=True)