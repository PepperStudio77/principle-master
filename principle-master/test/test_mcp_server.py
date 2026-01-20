#!/usr/bin/env python3
"""
Tests for MCP server module.
"""

import os
import sys
import unittest


class TestMCPServerImportPath(unittest.TestCase):
    """Test that the MCP server correctly sets up the Python path."""

    def test_import_path_resolves_to_principle_master_root(self):
        """Verify the sys.path modification points to the correct directory."""
        # Simulate the path calculation from mcp_server.py
        mcp_server_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "mcp",
            "mcp_server.py"
        )
        
        # This is the calculation used in mcp_server.py
        calculated_path = os.path.dirname(os.path.dirname(os.path.abspath(mcp_server_path)))
        
        # The path should point to the principle-master directory
        self.assertTrue(os.path.exists(calculated_path))
        self.assertTrue(os.path.isdir(calculated_path))
        
        # Verify the core module exists at this path
        core_path = os.path.join(calculated_path, "core")
        self.assertTrue(os.path.exists(core_path))
        self.assertTrue(os.path.isdir(core_path))
        
        # Verify state.py exists (required import in mcp_server.py)
        state_path = os.path.join(core_path, "state.py")
        self.assertTrue(os.path.exists(state_path))

    def test_import_path_not_nonexistent_subdirectory(self):
        """Verify the path doesn't point to a nonexistent 'principle-master' subdirectory."""
        mcp_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "mcp"
        )
        
        # The old buggy path would have been:
        wrong_path = os.path.join(mcp_dir, "principle-master")
        
        # This path should NOT exist
        self.assertFalse(os.path.exists(wrong_path))


class TestMCPServerModuleImport(unittest.TestCase):
    """Test that the MCP server can import its dependencies."""

    def test_core_state_module_importable(self):
        """Verify core.state module can be imported from the correct path."""
        # Add the principle-master root to path (same as mcp_server.py does)
        principle_master_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        if principle_master_root not in sys.path:
            sys.path.insert(0, principle_master_root)
        
        try:
            from core.state import JournalManager, WorkflowState
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import core.state: {e}")


if __name__ == "__main__":
    unittest.main()
