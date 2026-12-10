# Shared byte-preserving source regression used by the agentic gate and cohort.
def source_request($model; $expected_source; $max_tokens): {
  model: $model,
  messages: [
    {
      role: "system",
      content: "You are a coding agent. Use the provided tool exactly once and preserve source code byte for byte."
    },
    {
      role: "user",
      content: ("Call emit_source exactly once with content equal to the following line. Do not explain.\n" + $expected_source)
    }
  ],
  tools: [{
    type: "function",
    function: {
      name: "emit_source",
      description: "Emit source code without changing it",
      parameters: {
        type: "object",
        properties: {content: {type: "string"}},
        required: ["content"],
        additionalProperties: false
      }
    }
  }],
  tool_choice: "required",
  temperature: 0,
  max_tokens: $max_tokens,
  stream: false
};

def source_response_valid($expected):
  (.choices | length) == 1
  and .choices[0].finish_reason == "tool_calls"
  and ((.choices[0].message.tool_calls // []) | length) == 1
  and .choices[0].message.tool_calls[0].function.name == "emit_source"
  and ((.choices[0].message.tool_calls[0].function.arguments | fromjson).content == $expected);
