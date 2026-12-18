use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// Render Markdown content (headings, fenced code blocks, tables, lists, inline styles) into styled Ratatui lines.
pub fn render_markdown(text: &str) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let raw_lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;

    while i < raw_lines.len() {
        let line = raw_lines[i];
        let trimmed = line.trim_start();

        // Fenced code blocks.
        if let Some(fence_rest) = trimmed.strip_prefix("```") {
            let lang = fence_rest.trim();
            let header = if lang.is_empty() {
                "╭─ code ──────────────────────".to_string()
            } else {
                format!("╭─ {lang} ──────────────────────")
            };
            lines.push(Line::from(Span::styled(
                header,
                Style::default().fg(Color::DarkGray),
            )));
            i += 1;
            while i < raw_lines.len() && !raw_lines[i].trim_start().starts_with("```") {
                lines.push(Line::from(vec![
                    Span::styled("│ ", Style::default().fg(Color::DarkGray)),
                    Span::styled(
                        raw_lines[i].to_string(),
                        Style::default().fg(Color::Rgb(210, 224, 240)),
                    ),
                ]));
                i += 1;
            }
            lines.push(Line::from(Span::styled(
                "╰─────────────────────────────",
                Style::default().fg(Color::DarkGray),
            )));
            if i < raw_lines.len() {
                i += 1;
            }
            continue;
        }

        // Markdown pipe tables.
        if trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.len() > 2 {
            let mut tbl = Vec::new();
            while i < raw_lines.len() {
                let t = raw_lines[i].trim();
                if t.starts_with('|') && t.ends_with('|') {
                    tbl.push(t);
                    i += 1;
                } else {
                    break;
                }
            }
            render_table(&tbl, &mut lines);
            continue;
        }

        // Headings.
        if let Some(h) = trimmed.strip_prefix("### ") {
            lines.push(Line::from(Span::styled(
                h.to_string(),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
            i += 1;
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("## ") {
            lines.push(Line::from(Span::styled(
                h.to_string(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            i += 1;
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("# ") {
            lines.push(Line::from(Span::styled(
                h.to_string(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            )));
            i += 1;
            continue;
        }

        // Horizontal rule.
        if trimmed == "---" || trimmed == "***" {
            lines.push(Line::from(Span::styled(
                "────────────────────────────────────────",
                Style::default().fg(Color::DarkGray),
            )));
            i += 1;
            continue;
        }

        // Blockquotes.
        if let Some(q) = trimmed.strip_prefix("> ") {
            let mut spans = vec![Span::styled("┃ ", Style::default().fg(Color::DarkGray))];
            spans.extend(parse_inline_spans(q, Style::default().fg(Color::Gray).add_modifier(Modifier::ITALIC)));
            lines.push(Line::from(spans));
            i += 1;
            continue;
        }

        // Bullet lists.
        let indent_len = line.len() - trimmed.len();
        if let Some(rest) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let pad = " ".repeat(indent_len);
            let mut spans = vec![Span::styled(
                format!("{pad}  • "),
                Style::default().fg(Color::Cyan),
            )];
            spans.extend(parse_inline_spans(rest, Style::default().fg(Color::White)));
            lines.push(Line::from(spans));
            i += 1;
            continue;
        }

        lines.push(Line::from(parse_inline_spans(
            line,
            Style::default().fg(Color::White),
        )));
        i += 1;
    }

    if lines.is_empty() {
        lines.push(Line::from(""));
    }
    lines
}

/// Render a unified diff string with green/red syntax highlighting.
pub fn render_diff(diff: &str) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for line in diff.lines().take(60) {
        let styled = if line.starts_with("--- ") || line.starts_with("+++ ") {
            Span::styled(
                format!("  {line}"),
                Style::default()
                    .fg(Color::Gray)
                    .add_modifier(Modifier::BOLD),
            )
        } else if line.starts_with("@@ ") {
            Span::styled(format!("  {line}"), Style::default().fg(Color::Cyan))
        } else if line.starts_with('+') {
            Span::styled(
                format!("  {line}"),
                Style::default().fg(Color::Rgb(102, 187, 106)),
            )
        } else if line.starts_with('-') {
            Span::styled(
                format!("  {line}"),
                Style::default().fg(Color::Rgb(239, 83, 80)),
            )
        } else {
            Span::styled(format!("  {line}"), Style::default().fg(Color::DarkGray))
        };
        lines.push(Line::from(styled));
    }
    if diff.lines().count() > 60 {
        lines.push(Line::from(Span::styled(
            "  … diff truncated …",
            Style::default().fg(Color::DarkGray),
        )));
    }
    lines
}

fn render_table(raw_rows: &[&str], out: &mut Vec<Line<'static>>) {
    let parsed: Vec<Vec<String>> = raw_rows
        .iter()
        .map(|row| {
            row.trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_string())
                .collect()
        })
        .collect();
    if parsed.is_empty() {
        return;
    }
    let cols = parsed.iter().map(|r| r.len()).max().unwrap_or(0);
    if cols == 0 {
        return;
    }
    let mut widths = vec![3usize; cols];
    for row in &parsed {
        if is_separator_row(row) {
            continue;
        }
        for (idx, cell) in row.iter().enumerate() {
            widths[idx] = widths[idx].max(cell.chars().count()).min(44);
        }
    }

    for (r_idx, row) in parsed.iter().enumerate() {
        if is_separator_row(row) {
            let rule: Vec<String> = widths.iter().map(|w| "─".repeat(*w)).collect();
            out.push(Line::from(Span::styled(
                format!("├─{}─┤", rule.join("─┼─")),
                Style::default().fg(Color::DarkGray),
            )));
            continue;
        }
        let wrapped_cols: Vec<Vec<String>> = widths
            .iter()
            .enumerate()
            .map(|(c_idx, w)| {
                let val = row.get(c_idx).map(String::as_str).unwrap_or("");
                wrap_table_cell(val, *w)
            })
            .collect();
        let row_lines = wrapped_cols.iter().map(Vec::len).max().unwrap_or(1);
        let style = if r_idx == 0 {
            Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::White)
        };
        for line_idx in 0..row_lines {
            let mut cells = Vec::with_capacity(cols);
            for (c_idx, w) in widths.iter().enumerate() {
                let seg = wrapped_cols[c_idx]
                    .get(line_idx)
                    .map(String::as_str)
                    .unwrap_or("");
                let pad = w.saturating_sub(seg.chars().count());
                cells.push(format!("{seg}{}", " ".repeat(pad)));
            }
            out.push(Line::from(vec![
                Span::styled("│ ", Style::default().fg(Color::DarkGray)),
                Span::styled(cells.join(" │ "), style),
                Span::styled(" │", Style::default().fg(Color::DarkGray)),
            ]));
        }
    }
}

fn wrap_table_cell(text: &str, width: usize) -> Vec<String> {
    if width == 0 || text.chars().count() <= width {
        return vec![text.to_string()];
    }
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0usize;
    for word in text.split_whitespace() {
        let wlen = word.chars().count();
        if cur_len > 0 && cur_len + 1 + wlen <= width {
            cur.push(' ');
            cur.push_str(word);
            cur_len += 1 + wlen;
        } else if cur_len == 0 && wlen <= width {
            cur.push_str(word);
            cur_len = wlen;
        } else {
            if !cur.is_empty() {
                lines.push(std::mem::take(&mut cur));
                cur_len = 0;
            }
            if wlen <= width {
                cur.push_str(word);
                cur_len = wlen;
            } else {
                let mut buf = String::new();
                for ch in word.chars() {
                    buf.push(ch);
                    if buf.chars().count() == width {
                        lines.push(std::mem::take(&mut buf));
                    }
                }
                if !buf.is_empty() {
                    cur = buf;
                    cur_len = cur.chars().count();
                }
            }
        }
    }
    if !cur.is_empty() || lines.is_empty() {
        lines.push(cur);
    }
    lines
}

fn is_separator_row(row: &[String]) -> bool {
    !row.is_empty()
        && row.iter().all(|c| {
            let t = c.trim();
            !t.is_empty() && t.chars().all(|ch| ch == '-' || ch == ':')
        })
}

fn parse_inline_spans(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut buf = String::new();

    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>, style: Style| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), style));
        }
    };

    while i < n {
        // Inline code: `...`
        if chars[i] == '`'
            && let Some(end) = find_char(&chars, i + 1, '`')
        {
            flush(&mut buf, &mut spans, base);
            let code: String = chars[i + 1..end].iter().collect();
            spans.push(Span::styled(
                format!(" {code} "),
                Style::default()
                    .fg(Color::Rgb(130, 212, 255))
                    .bg(Color::Rgb(38, 43, 54))
                    .add_modifier(Modifier::BOLD),
            ));
            i = end + 1;
            continue;
        }

        // Bold: **...**
        if i + 1 < n
            && chars[i] == '*'
            && chars[i + 1] == '*'
            && let Some(end) = find_double(&chars, i + 2, '*')
        {
            flush(&mut buf, &mut spans, base);
            let bold_txt: String = chars[i + 2..end].iter().collect();
            spans.push(Span::styled(bold_txt, base.add_modifier(Modifier::BOLD)));
            i = end + 2;
            continue;
        }

        // Markdown link: [label](url)
        if chars[i] == '['
            && let Some(close_bracket) = find_char(&chars, i + 1, ']')
            && close_bracket + 1 < n
            && chars[close_bracket + 1] == '('
            && let Some(close_paren) = find_char(&chars, close_bracket + 2, ')')
        {
            flush(&mut buf, &mut spans, base);
            let label: String = chars[i + 1..close_bracket].iter().collect();
            spans.push(Span::styled(
                label,
                Style::default()
                    .fg(Color::Rgb(100, 181, 246))
                    .add_modifier(Modifier::UNDERLINED),
            ));
            i = close_paren + 1;
            continue;
        }

        buf.push(chars[i]);
        i += 1;
    }

    flush(&mut buf, &mut spans, base);
    if spans.is_empty() {
        spans.push(Span::styled("", base));
    }
    spans
}

fn find_char(chars: &[char], start: usize, target: char) -> Option<usize> {
    (start..chars.len()).find(|&idx| chars[idx] == target)
}

fn find_double(chars: &[char], start: usize, target: char) -> Option<usize> {
    if start + 1 >= chars.len() {
        return None;
    }
    (start..chars.len() - 1).find(|&idx| chars[idx] == target && chars[idx + 1] == target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_markdown_blocks_and_diff() {
        let md = "# Title\n- item **bold** and `code`\n```rust\nfn main() {}\n```\n| a | b |\n| --- | --- |\n| 1 | 2 |\n";
        let lines = render_markdown(md);
        assert!(lines.len() >= 7);
        let diff_lines = render_diff("--- a/x.rs\n+++ b/x.rs\n@@ -1,1 +1,1 @@\n-old\n+new");
        assert_eq!(diff_lines.len(), 5);

        let long_table = "| Servicios | Detalle |\n| --- | --- |\n| `systemd` | `kaede-agentd`, `kaede-watchdog`, `kaede-automount` |\n";
        let t_rendered: String = render_markdown(long_table)
            .into_iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(t_rendered.contains("kaede-automount"), "{t_rendered}");
    }
}
