import unittest

from html_to_md import convert


class RelativeLinksTest(unittest.TestCase):
    def render(self, source):
        return convert(
            '<article><a href="../other.html?q=1#part">next</a>'
            '<img src="img/plot.png"><a href="#section">here</a>'
            '<a href="https://other.test/">external</a></article>',
            selector="article", strip_selectors=(), code_language="",
            include_frontmatter=False, source=source,
        )

    def test_page_url(self):
        md = self.render("https://docs.test/guide/page.html")
        self.assertIn("(https://docs.test/other.html?q=1#part)", md)
        self.assertIn("(https://docs.test/guide/img/plot.png)", md)
        self.assertIn("(#section)", md)
        self.assertIn("(https://other.test/)", md)

    def test_local_file_without_base(self):
        self.assertIn("(../other.html?q=1#part)", self.render("/tmp/file.html"))


if __name__ == "__main__":
    unittest.main()
