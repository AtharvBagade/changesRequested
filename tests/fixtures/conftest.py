# Fixture repos are data for chreq to index and review, not part of this suite.
# Their own test files import fixture packages that are not on the path.
collect_ignore_glob = ["*/tests/*"]
