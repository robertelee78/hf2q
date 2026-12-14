"""Adversarial SSE byte sequences for the recorder, not native evidence."""
import json
import unittest

from adr070_protocol import decode


def chunk(delta, finish=None, identity='first'):
    return b'data: ' + json.dumps({
        'object': 'chat.completion.chunk', 'id': identity, 'model': 'm', 'created': 1,
        'system_fingerprint': 'control',
        'choices': [{'index': 0, 'finish_reason': finish, 'delta': delta}],
    }).encode() + b'\n\n'


ROLE = chunk({'role': 'assistant'})
STOP = chunk({}, 'stop')
DONE = b'data: [DONE]\n\n'


class ProtocolEdges(unittest.TestCase):
    def test_terminal_and_lane_identity_are_not_interchangeable(self):
        for data in [ROLE + STOP, ROLE + DONE, ROLE + STOP + DONE + DONE,
                     ROLE + STOP + chunk({'content': 'late'}) + DONE,
                     ROLE + chunk({'content': 'other'}, identity='second') + STOP + DONE]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                decode(True, data, lambda *args, **kwargs: None)

    def test_interleaved_tool_fragments_and_reasoning_remain_distinct(self):
        def call(index, **fields):
            return chunk({'tool_calls': [{'index': index, **fields}]})
        raw = (ROLE + b': keepalive\n\n' + chunk({'reasoning_content': 'check'}) +
               call(0, id='a', type='function', function={'name': 'read', 'arguments': '{"path":'}) +
               call(1, id='b', type='function', function={'name': 'stat', 'arguments': '{}'}) +
               call(0, function={'arguments': '"a.rs"}'}) + chunk({}, 'tool_calls') + DONE)
        message, reason, _ = decode(True, raw, lambda *args, **kwargs: None)
        self.assertEqual(reason, 'tool_calls')
        self.assertNotIn('content', message)
        self.assertEqual(message['reasoning_content'], 'check')
        self.assertEqual([(c['id'], c['function']['name'], json.loads(c['function']['arguments']))
                          for c in message['tool_calls']], [('a', 'read', {'path': 'a.rs'}), ('b', 'stat', {})])


if __name__ == '__main__':
    unittest.main()
