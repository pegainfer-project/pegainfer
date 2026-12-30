import unittest
from unittest.mock import patch

from html_to_md import convert, load_html


class RelativeLinksTest(unittest.TestCase):
    def render(self, source):
        return convert(
            '<article><a href="../other.html?q=1#part">next</a>'
            '<img src="img/plot.png"><a href="#section">here</a>'
            '<a href="https://other.test/">external</a></article>',
            selector="article", strip_selectors=(), code_language="",
            include_frontmatter=False, source=source,
        )

    @patch("html_to_md.urlopen")
    def test_redirect_to_directory(self, urlopen):
        response = urlopen.return_value.__enter__.return_value
        response.headers.get_content_charset.return_value = None
        response.geturl.return_value = "https://docs.test/guide/"
        response.read.return_value = b'<article><a href="next">Next</a><img src="image.png"></article>'
        html, source = load_html(input_path=None, url="https://docs.test/guide")
        md = convert(html, selector="article", strip_selectors=(), code_language="",
                     include_frontmatter=False, source=source)
        self.assertIn("(https://docs.test/guide/next)", md)
        self.assertIn("(https://docs.test/guide/image.png)", md)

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
