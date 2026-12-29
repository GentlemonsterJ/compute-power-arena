"""Small CBC feasibility check, kept separate from the authors' Gurobi campaign."""
import json
from original import OUT, re, ci
import pulp
instance=ci.Instance(3,3,72,seed=3,renewPow=re.renewable_production_bell())
model,snapshot=instance.create_problem(True,'bell',[4]*4,.6,0,[None])
solver=pulp.PULP_CBC_CMD(msg=False,timeLimit=60,threads=1,logPath=str(OUT/'cbc.log'))
model.solve(solver)
result=dict(tasks=3,services=3,seed=3,available=pulp.listSolvers(onlyAvailable=True),
            solver=solver.name,status=pulp.LpSolution[model.sol_status],objective=pulp.value(model.objective),
            variables=len(model.variables()),constraints=len(model.constraints))
(OUT/'cbc.json').write_text(json.dumps(result,indent=2))
print(result)
