"""Exercise the upload metadata gate without building a deliberately broken wheel."""
import unittest

from check_dist import check_metadata


class MetadataTests(unittest.TestCase):
    def test_description_and_core_metadata(self):
        description = "# An audio metric\n"
        valid = (
            "Metadata-Version: 2.4\nName: example\nVersion: 1.0\n"
            "Description-Content-Type: text/markdown\n\n" + description
        ).encode()
        check_metadata(valid, description)
        for old, new in (
            (b"Version: 1.0", b"Version: invalid"),
            (b"text/markdown", b"text/plain"),
            (b"Description-Content-Type: text/markdown\n", b""),
            (description.encode(), b""),
            (description.encode(), b"Unrelated text"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises((ValueError, ExceptionGroup)):
                check_metadata(valid.replace(old, new), description)


if __name__ == "__main__":
    unittest.main()
