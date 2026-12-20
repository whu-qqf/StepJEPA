"""CPU-only graph fixtures. Run with the deployment tree as the working directory."""
from types import SimpleNamespace as Obj
import unittest
from dynamic import GraphGuard

def endpoint(gid=1, name='_NODE_NAME_UNKNOWN_', kind='unitree_hg/msg/LowCmd'):
    return Obj(node_name=name, node_namespace='/', topic_type=kind, endpoint_gid=[gid]*16)

class Node:
    def __init__(self, commands):
        self.commands=commands
        self.odom=[endpoint(3, 'odom', 'nav_msgs/msg/Odometry')]
        self.publishers=[Obj(topic_name='/parameter_events')]
        self.delta=0

    def get_name(self):
        return 'recorder'

    def get_publishers_info_by_topic(self, topic):
        return self.commands if topic=='/lowcmd' else self.odom

    def count_publishers(self, topic):
        return len(self.commands)+self.delta

class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.meta={'graph_checks':0}
        self.check=GraphGuard(self.meta).check
        self.node=Node([endpoint()])

    def test_stable_external(self):
        for _ in range(246):
            self.check(self.node)
        self.assertEqual(self.meta['lowcmd_start'],1)
        self.assertEqual(self.meta['own_lowcmd_last'],0)
        self.assertEqual(self.meta['graph_checks'],246)

    def test_absent_then_new(self):
        self.check(Node([]))
        self.check(Node([]))
        self.assertRaises(RuntimeError,self.check,self.node)

    def test_disappearance(self):
        self.check(self.node)
        self.assertRaises(RuntimeError,self.check,Node([]))

    def test_new_gid_same_count(self):
        self.check(self.node)
        self.assertRaises(RuntimeError,self.check,Node([endpoint(9)]))

    def test_rejected_baselines(self):
        for cmds in ([endpoint(),endpoint(5)], [endpoint(0)], [endpoint(name='StepJEPA')],
                     [endpoint(name='recorder')], [endpoint(kind='unrelated')]):
            with self.subTest(cmds=cmds):
                self.assertRaises(RuntimeError,GraphGuard({'graph_checks':0}).check,Node(cmds))

    def test_graph_discrepancy(self):
        self.node.delta=1
        self.assertRaises(RuntimeError,self.check,self.node)

    def test_local_publisher(self):
        self.node.publishers.append(Obj(topic_name='/lowcmd'))
        self.assertRaises(RuntimeError,self.check,self.node)

    def test_changed_odom(self):
        self.check(self.node)
        self.node.odom[0].endpoint_gid[0]=4
        self.assertRaises(RuntimeError,self.check,self.node)

if __name__=='__main__':
    unittest.main()
