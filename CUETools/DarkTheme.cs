using System;
using System.Collections.Generic;
using System.Drawing;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using Microsoft.Win32;

namespace JDP
{
    // When dark ("Dark", or "System" while Windows uses dark apps), every form is recolored as it appears.
    static class DarkTheme
    {
        static readonly Color Back = Color.FromArgb(32, 32, 32);
        static readonly Color Field = Color.FromArgb(43, 43, 43);
        static readonly Color Border = Color.FromArgb(80, 80, 80);
        static readonly Color Text = Color.FromArgb(230, 230, 230);
        static readonly Color Link = Color.FromArgb(100, 180, 255);
        static readonly List<WeakReference> done = new List<WeakReference>();

        [DllImport("uxtheme.dll", CharSet = CharSet.Unicode)]
        static extern int SetWindowTheme(IntPtr hWnd, string app, string idList);
        [DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr hWnd, int attr, ref int value, int size);

        public static void Install(string theme)
        {
            object light = Registry.GetValue(@"HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize", "AppsUseLightTheme", 1);
            bool dark = theme == "Dark" || (theme != "Light" && light is int && (int)light == 0);
            if (!dark || SystemInformation.HighContrast)
                return;
            ToolStripManager.Renderer = new Renderer();
            Application.Idle += (s, e) => ApplyOpenForms();
            // Modal dialogs and their first paint do not always raise Idle in time.
            var timer = new Timer { Interval = 50 };
            timer.Tick += (s, e) => ApplyOpenForms();
            timer.Start();
        }

        static void ApplyOpenForms()
        {
            done.RemoveAll(r => !r.IsAlive);
            for (int i = 0; i < Application.OpenForms.Count; i++)
            {
                Form f = Application.OpenForms[i];
                if (done.Exists(r => r.Target == f))
                    continue;
                done.Add(new WeakReference(f));
                int on = 1;
                DwmSetWindowAttribute(f.Handle, 20, ref on, 4);
                Apply(f);
                f.Refresh();
            }
        }

        static void Apply(Control c)
        {
            bool field = c is TextBoxBase || c is ListBox || c is ListView || c is TreeView || c is ComboBox || c is UpDownBase;
            c.BackColor = field ? Field : Back;
            c.ForeColor = Text;

            var button = c as Button;
            if (button != null)
            {
                button.FlatStyle = FlatStyle.Flat;
                button.FlatAppearance.BorderColor = Border;
                button.BackColor = Field;
            }
            var combo = c as ComboBox;
            if (combo != null && combo.DrawMode == DrawMode.Normal)
                combo.FlatStyle = FlatStyle.Flat;
            var link = c as LinkLabel;
            if (link != null)
                link.LinkColor = link.ActiveLinkColor = link.VisitedLinkColor = Link;
            var grid = c as DataGridView;
            if (grid != null)
            {
                grid.EnableHeadersVisualStyles = false;
                grid.BackgroundColor = Back;
                grid.GridColor = Border;
                foreach (var style in new[] { grid.DefaultCellStyle, grid.ColumnHeadersDefaultCellStyle, grid.RowHeadersDefaultCellStyle })
                {
                    style.BackColor = Field;
                    style.ForeColor = Text;
                }
            }
            var props = c as PropertyGrid;
            if (props != null)
            {
                props.ViewBackColor = Field;
                props.ViewForeColor = props.HelpForeColor = props.CategoryForeColor = Text;
                props.HelpBackColor = Back;
                props.LineColor = Border;
            }
            var tabs = c as TabControl;
            if (tabs != null)
            {
                // Native tab frames cannot be recolored, so paint the whole control.
                var setStyle = typeof(Control).GetMethod("SetStyle", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
                setStyle.Invoke(tabs, new object[] { ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true });
                tabs.Paint += PaintTabs;
                tabs.SelectedIndexChanged += (s, e) => tabs.Invalidate();
            }
            var page = c as TabPage;
            if (page != null)
                page.UseVisualStyleBackColor = false;
            var strip = c as ToolStrip;
            if (strip != null)
                strip.Renderer = new Renderer();
            if (strip != null)
                foreach (ToolStripItem item in strip.Items)
                    Apply(item);

            if (c is GroupBox)
                c.Paint += PaintGroup;
            if (c is RadioButton || c is CheckBox || c is Button)
                c.Paint += PaintDisabled;
            if (c is TextBoxBase || c is ComboBox || c is UpDownBase || c is TrackBar)
                new Overlay(c);

            // Dark scrollbars, tree and list glyphs.
            SetWindowTheme(c.Handle, c is ComboBox ? "DarkMode_CFD" : field || c is ScrollableControl || c is DataGridView || c is ScrollBar ? "DarkMode_Explorer" : null, null);
            if (c is GroupBox || c is CheckBox || c is RadioButton)
                c.ForeColor = Text;

            // The classic (unthemed) progress bar honours BackColor.
            if (c is ProgressBar)
            {
                SetWindowTheme(c.Handle, "", "");
                c.BackColor = Back;
                c.ForeColor = Color.FromArgb(0, 120, 215);
            }

            if (c.ContextMenuStrip != null)
                Apply(c.ContextMenuStrip);
            foreach (Control child in c.Controls)
                Apply(child);
        }

        static void Apply(ToolStripItem item)
        {
            item.ForeColor = Text;
            var status = item as ToolStripStatusLabel;
            if (status != null)
                status.BorderSides = ToolStripStatusLabelBorderSides.None;
            var bar = item as ToolStripProgressBar;
            if (bar != null)
                Apply(bar.ProgressBar);
            if (item is ToolStripTextBox || item is ToolStripComboBox)
                item.BackColor = Field;
            var drop = item as ToolStripDropDownItem;
            if (drop != null)
                foreach (ToolStripItem child in drop.DropDownItems)
                    Apply(child);
        }

        static readonly Color Dim = Color.FromArgb(145, 145, 145);

        static void PaintTabs(object sender, PaintEventArgs e)
        {
            var tabs = (TabControl)sender;
            e.Graphics.Clear(Back);
            if (tabs.TabCount == 0)
                return;
            int top = tabs.GetTabRect(0).Bottom;
            using (var pen = new Pen(Border))
                e.Graphics.DrawLine(pen, 0, top, tabs.Width, top);
            for (int i = 0; i < tabs.TabCount; i++)
            {
                var r = tabs.GetTabRect(i);
                bool selected = i == tabs.SelectedIndex;
                if (selected)
                {
                    using (var brush = new SolidBrush(Field))
                        e.Graphics.FillRectangle(brush, r);
                    using (var brush = new SolidBrush(Color.FromArgb(0, 120, 215)))
                        e.Graphics.FillRectangle(brush, r.Left, r.Bottom - 2, r.Width, 2);
                }
                TextRenderer.DrawText(e.Graphics, tabs.TabPages[i].Text, tabs.Font, r, selected ? Text : Dim);
            }
        }

        static void PaintGroup(object sender, PaintEventArgs e)
        {
            var box = (GroupBox)sender;
            e.Graphics.Clear(box.BackColor);
            Size size = TextRenderer.MeasureText(box.Text, box.Font);
            int top = size.Height / 2;
            using (var pen = new Pen(Border))
                e.Graphics.DrawRectangle(pen, 0, top, box.Width - 1, box.Height - top - 1);
            TextRenderer.DrawText(e.Graphics, box.Text, box.Font, new Point(7, 0), box.Enabled ? Text : Dim, box.BackColor);
        }

        // Windows draws disabled captions almost black on dark backgrounds, so redraw them.
        static void PaintDisabled(object sender, PaintEventArgs e)
        {
            var c = (ButtonBase)sender;
            if (c.Enabled || c.Text.Length == 0)
                return;
            bool push = c is Button;
            var area = push ? Rectangle.Inflate(c.ClientRectangle, -2, -2) : new Rectangle(16, 0, c.Width - 16, c.Height);
            using (var brush = new SolidBrush(c.BackColor))
                e.Graphics.FillRectangle(brush, area);
            TextRenderer.DrawText(e.Graphics, c.Text, c.Font, area, Dim,
                TextFormatFlags.HidePrefix | TextFormatFlags.VerticalCenter | (push ? TextFormatFlags.HorizontalCenter : TextFormatFlags.Left));
        }

        // Paints over the light borders, disabled fill and tick marks that native controls draw themselves.
        class Overlay : NativeWindow
        {
            [DllImport("user32.dll")]
            static extern IntPtr GetWindowDC(IntPtr hWnd);
            [DllImport("user32.dll")]
            static extern int ReleaseDC(IntPtr hWnd, IntPtr dc);

            readonly Control c;

            public Overlay(Control control)
            {
                c = control;
                AssignHandle(c.Handle);
                c.HandleCreated += (s, e) => AssignHandle(c.Handle);
                c.HandleDestroyed += (s, e) => ReleaseHandle();
                c.Invalidate();
            }

            protected override void WndProc(ref Message m)
            {
                base.WndProc(ref m);
                // WM_PAINT, WM_NCPAINT
                if (m.Msg != 0x000F && m.Msg != 0x0085)
                    return;
                IntPtr dc = GetWindowDC(Handle);
                using (var g = Graphics.FromHdc(dc))
                    Draw(g);
                ReleaseDC(Handle, dc);
            }

            void Draw(Graphics g)
            {
                var all = new Rectangle(0, 0, c.Width, c.Height);
                var track = c as TrackBar;
                if (track != null)
                {
                    // Tick marks sit between the thumb and the numbers.
                    int count = track.Maximum - track.Minimum;
                    using (var pen = new Pen(Dim))
                        for (int i = 0; count > 0 && i <= count; i++)
                        {
                            int x = 13 + i * (c.Width - 27) / count;
                            g.DrawLine(pen, x, 23, x, 26);
                        }
                    return;
                }
                var combo = c as ComboBox;
                if (combo != null && !combo.Enabled)
                {
                    using (var brush = new SolidBrush(Back))
                        g.FillRectangle(brush, all);
                    TextRenderer.DrawText(g, combo.Text, combo.Font, Rectangle.Inflate(all, -3, 0), Dim,
                        TextFormatFlags.VerticalCenter | TextFormatFlags.Left);
                }
                using (var pen = new Pen(Border))
                    g.DrawRectangle(pen, 0, 0, c.Width - 1, c.Height - 1);
                using (var pen = new Pen(Field))
                    if (!(c is TextBoxBase && ((TextBoxBase)c).Multiline))
                        g.DrawRectangle(pen, 1, 1, c.Width - 3, c.Height - 3);
            }
        }

        class Renderer : ToolStripProfessionalRenderer
        {
            public Renderer() : base(new Colors()) { }

            protected override void OnRenderToolStripBorder(ToolStripRenderEventArgs e)
            {
                if (e.ToolStrip is ToolStripDropDown)
                    base.OnRenderToolStripBorder(e);
            }

            protected override void OnRenderItemText(ToolStripItemTextRenderEventArgs e)
            {
                e.TextColor = Text;
                base.OnRenderItemText(e);
            }

            protected override void OnRenderArrow(ToolStripArrowRenderEventArgs e)
            {
                e.ArrowColor = Text;
                base.OnRenderArrow(e);
            }
        }

        class Colors : ProfessionalColorTable
        {
            public override Color ToolStripDropDownBackground { get { return Field; } }
            public override Color MenuBorder { get { return Border; } }
            public override Color MenuItemBorder { get { return Border; } }
            public override Color MenuItemSelected { get { return Border; } }
            public override Color MenuItemSelectedGradientBegin { get { return Border; } }
            public override Color MenuItemSelectedGradientEnd { get { return Border; } }
            public override Color MenuItemPressedGradientBegin { get { return Field; } }
            public override Color MenuItemPressedGradientEnd { get { return Field; } }
            public override Color MenuStripGradientBegin { get { return Back; } }
            public override Color MenuStripGradientEnd { get { return Back; } }
            public override Color ToolStripGradientBegin { get { return Back; } }
            public override Color ToolStripGradientMiddle { get { return Back; } }
            public override Color ToolStripGradientEnd { get { return Back; } }
            public override Color ToolStripBorder { get { return Back; } }
            public override Color ToolStripContentPanelGradientBegin { get { return Back; } }
            public override Color ToolStripContentPanelGradientEnd { get { return Back; } }
            public override Color ToolStripPanelGradientBegin { get { return Back; } }
            public override Color ToolStripPanelGradientEnd { get { return Back; } }
            public override Color StatusStripGradientBegin { get { return Back; } }
            public override Color StatusStripGradientEnd { get { return Back; } }
            public override Color ImageMarginGradientBegin { get { return Field; } }
            public override Color ImageMarginGradientMiddle { get { return Field; } }
            public override Color ImageMarginGradientEnd { get { return Field; } }
            public override Color ButtonSelectedGradientBegin { get { return Border; } }
            public override Color ButtonSelectedGradientMiddle { get { return Border; } }
            public override Color ButtonSelectedGradientEnd { get { return Border; } }
            public override Color ButtonPressedGradientBegin { get { return Field; } }
            public override Color ButtonPressedGradientMiddle { get { return Field; } }
            public override Color ButtonPressedGradientEnd { get { return Field; } }
            public override Color ButtonCheckedGradientBegin { get { return Border; } }
            public override Color ButtonCheckedGradientEnd { get { return Border; } }
            public override Color SeparatorDark { get { return Border; } }
            public override Color SeparatorLight { get { return Back; } }
        }
    }
}
