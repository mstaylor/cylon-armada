#include "dag_compiler.hpp"

namespace cylon_armada {

const AgentOperator* AgentDAGCompiler::FindOperator(const WorkflowDAG& dag,
                                                    const std::string& name) const {
  for (const auto& op : dag.operators) {
    if (op.name == name) return &op;
  }
  return nullptr;
}

bool AgentDAGCompiler::EdgeCompatible(const AgentOperator& producer,
                                      const AgentOperator& consumer,
                                      std::string* reason) const {
  const std::shared_ptr<arrow::Schema>& P = producer.schema_out;
  const std::shared_ptr<arrow::Schema>& C = consumer.schema_in;
  for (const auto& consumer_field : C->fields()) {
    const std::string& name = consumer_field->name();
    const std::vector<int> matches = P->GetAllFieldIndices(name);
    if (matches.empty()) {
      *reason = "missing consumer field: " + name;
      return false;
    }
    if (matches.size() > 1) {
      *reason = "ambiguous producer field: " + name;
      return false;
    }
    const std::shared_ptr<arrow::Field>& producer_field = P->field(matches.front());
    if (!producer_field->type()->Equals(*consumer_field->type())) {
      *reason = "type mismatch at field " + name + ": producer " +
                producer_field->type()->ToString() + " vs consumer " +
                consumer_field->type()->ToString();
      return false;
    }
    if (producer_field->nullable() && !consumer_field->nullable()) {
      *reason = "nullable producer field feeds non-nullable consumer field: " + name;
      return false;
    }
  }
  return true;
}

std::vector<EdgePlan> AgentDAGCompiler::CheckEdges(const WorkflowDAG& dag) const {
  std::vector<EdgePlan> out;
  for (const auto& e : dag.edges) {
    EdgePlan ep;
    ep.producer = e.first;
    ep.consumer = e.second;
    const AgentOperator* prod = FindOperator(dag, e.first);
    const AgentOperator* cons = FindOperator(dag, e.second);
    if (prod == nullptr || cons == nullptr) {
      ep.mode = TransferMode::Convert;
      ep.note = "edge references unknown operator";
    } else {
      std::string reason;
      if (EdgeCompatible(*prod, *cons, &reason)) {
        ep.mode = TransferMode::ZeroCopy;
        ep.note = "";
      } else {
        ep.mode = TransferMode::Convert;
        ep.note = reason;
      }
    }
    out.push_back(ep);
  }
  return out;
}

CompileResult AgentDAGCompiler::Compile(const WorkflowDAG& dag) const {
  CompileResult r;
  r.ok = true;
  for (const auto& e : dag.edges) {
    const AgentOperator* prod = FindOperator(dag, e.first);
    const AgentOperator* cons = FindOperator(dag, e.second);
    if (prod == nullptr || cons == nullptr) {
      r.ok = false;
      r.error_message = "edge " + e.first + " -> " + e.second +
                        " references unknown operator";
      return r;
    }
    std::string reason;
    if (!EdgeCompatible(*prod, *cons, &reason)) {
      r.ok = false;
      r.error_message = "schema_mismatch on edge " + e.first + " -> " + e.second +
                        ": " + reason;
      return r;
    }
    EdgePlan ep;
    ep.producer = e.first;
    ep.consumer = e.second;
    ep.mode = TransferMode::ZeroCopy;
    ep.note = "";
    r.plan.edges.push_back(ep);
  }
  for (const auto& op : dag.operators) {
    r.plan.assignments[op.name] = op.pattern;
  }
  return r;
}

}  // namespace cylon_armada
