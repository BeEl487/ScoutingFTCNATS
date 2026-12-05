from ingest.ftc_events_fetch import parse_matches, parse_rankings

ROW = """<tr class="" id="match%dа">""".replace("а", "a")


def _row(n, scores):
    link = "<a href='/2026/AUCMP/qualifications/%d'>Q</a>" % n if scores else "Qualification %d" % n
    t = "".join(f"""<td id="team{i}_{n}"><span class='team-cell'><a href="/2026/team/{100 + i}">{100 + i}</a></span></td>"""
                for i in range(1, 5))
    sc = ('<div class="danger compactMode50">59</div><div class="info compactMode50"><b>139</b></div>' if scores
          else '<div class="danger compactMode50"></div><div class="info compactMode50"></div>')
    return f'<tr class="" id="match{n}a"><td class="match-number-link">{link}</td>{t}<td>{sc}</td></tr>'


def test_parse_matches():
    ms = parse_matches("<tbody>" + _row(1, True) + _row(2, False) + "</tbody>")
    assert [m["num"] for m in ms] == [1, 2]
    assert ms[0]["red_score"] == 59 and ms[0]["blue_score"] == 139 and ms[0]["blue2"] == 104
    assert ms[1]["red_score"] is None


def test_parse_rankings():
    tr = ('<tr>\n<td class="border-top border-start border-bottom">2</td><td><a href="/2026/team/11146">11146 X</a></td>'
          '<td title="Ranking Points: 6.00">6.00</td><td title="Average alliance match points: 173.00">173.00</td>'
          '<td title="Average number of tips: 7.50">7.50</td><td title="Average auto points: 41.00">41.00</td>'
          '<td>2-0-0</td><td>2</td>\n</tr>')
    r = parse_rankings(tr)
    assert r and r[0]["team"] == 11146 and r[0]["avg_rp"] == 6.0 and r[0]["plays"] == 2
