# 诊断CBC配置
import pyomo.environ as pyo
from pyomo.opt import SolverFactory
import pyomo.version as pyomo_version

print("Pyomo版本:", pyomo_version.version)

# 测试CBC
solver = SolverFactory('cbc')
if solver.available():
    print("✅ CBC求解器已正确配置")
    # 测试求解一个小问题
    model = pyo.ConcreteModel()
    model.x = pyo.Var(within=pyo.NonNegativeReals)
    model.obj = pyo.Objective(expr=model.x, sense=pyo.minimize)
    results = solver.solve(model, tee=False)
    print("results",results)
    print("✅ 测试求解成功")
else:
    print("❌ CBC求解器不可用")
    
    # 检查其他求解器
    for solver_name in ['glpk', 'gurobi', 'bonmin', 'cbc']:
        solver = SolverFactory(solver_name)
        if solver.available():
            print(f"✅ 备选求解器 {solver_name} 可用")