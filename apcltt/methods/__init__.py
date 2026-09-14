from methods.action_predictive_ssl import ActionPredictiveSSL
from methods.linear_eval import OnlineLinearEval
from methods.ssl import SSL

MODULES = {
    "action_predictive": ActionPredictiveSSL,
    "ssl": SSL,
    "linear_eval": OnlineLinearEval
}