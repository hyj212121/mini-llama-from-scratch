"""CI verifier regressions; no engine build or external dependencies."""
import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

from verify_native import cmake_platform, validate_junit, visual_studio_instance


def report():
    # Schema emitted by CTest 3.31 and 4.4/4.5, including no errors counter.
    suite = ET.Element("testsuite", tests="2", failures="0", disabled="0", skipped="0")
    for name in ("ops", "cli_smoke"):
        case = ET.SubElement(suite, "testcase", name=name, status="run")
        ET.SubElement(case, "properties")
        ET.SubElement(case, "system-out").text = "PASS"
    return suite


class JUnitTests(unittest.TestCase):
    def validate(self, suite):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.xml"
            ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)
            validate_junit(path, {"ops", "cli_smoke"})

    def test_complete_report(self):
        self.validate(report())
        suite = report()
        suite.set("errors", "0")
        self.validate(suite)

    def test_nonzero_or_missing_counters(self):
        for field in ("tests", "failures", "disabled", "skipped", "errors"):
            with self.subTest(field=field):
                suite = report()
                suite.set(field, "99")
                with self.assertRaises(RuntimeError):
                    self.validate(suite)
        for field in ("tests", "failures", "disabled", "skipped"):
            with self.subTest(missing=field):
                suite = report()
                del suite.attrib[field]
                with self.assertRaises(RuntimeError):
                    self.validate(suite)

    def test_missing_duplicate_or_unexpected_names(self):
        suite = report()
        suite.remove(suite[1])
        with self.assertRaises(RuntimeError):
            self.validate(suite)
        for name in ("ops", "unregistered"):
            with self.subTest(name=name):
                suite = report()
                suite[1].set("name", name)
                with self.assertRaises(RuntimeError):
                    self.validate(suite)

    def test_nonpassing_case_status(self):
        for status in ("fail", "notrun", "disabled", "", "unknown"):
            with self.subTest(status=status):
                suite = report()
                suite[1].set("status", status)
                with self.assertRaises(RuntimeError):
                    self.validate(suite)

    def test_nonpassing_case_elements(self):
        for element in ("failure", "error", "skipped", "disabled"):
            with self.subTest(element=element):
                suite = report()
                ET.SubElement(suite[1], element)
                with self.assertRaises(RuntimeError):
                    self.validate(suite)

    def test_invalid_root_or_nested_case(self):
        with self.assertRaises(RuntimeError):
            self.validate(ET.Element("testsuites"))
        suite = report()
        ET.SubElement(suite[1], "testcase", name="extra", status="run")
        with self.assertRaises(RuntimeError):
            self.validate(suite)
        suite = report()
        ET.SubElement(suite, "failure")
        with self.assertRaises(RuntimeError):
            self.validate(suite)

    def test_absent_or_malformed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.xml"
            with self.assertRaises(FileNotFoundError):
                validate_junit(path, {"ops"})
            path.write_text("<testsuite>", encoding="utf-8")
            with self.assertRaises(ET.ParseError):
                validate_junit(path, {"ops"})


class GeneratorTests(unittest.TestCase):
    def test_visual_studio_instance_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            instance = dict(isComplete=True, isLaunchable=True,
                            installationVersion="18.13.12503.80",
                            installationPath=directory)
            expected = Path(directory).resolve()
            self.assertEqual(visual_studio_instance([instance], 18),
                             (expected, "18.13.12503.80"))
            for invalid in ([], [instance, instance], [dict(instance, isComplete=False)],
                            [dict(instance, isLaunchable=False)],
                            [dict(instance, installationVersion="17.14.0.0")],
                            [dict(instance, installationPath=str(expected / "missing"))]):
                with self.subTest(invalid=invalid):
                    with self.assertRaises(RuntimeError):
                        visual_studio_instance(invalid, 18)

    def test_windows_target_generators(self):
        self.assertEqual(cmake_platform("Windows", "x64", "Release"),
                         (["-G", "Visual Studio 17 2022", "-A", "x64"], "MSVC", "x64"))
        self.assertEqual(cmake_platform("Windows", "arm64", "Release"),
                         (["-G", "Visual Studio 18 2026", "-A", "ARM64"], "MSVC", "ARM64"))


if __name__ == "__main__":
    unittest.main()
