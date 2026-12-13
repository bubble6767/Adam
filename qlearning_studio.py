"""Q-learning Studio 项目主界面；学习算法统一使用 qlearning_core。

运行 python qlearning_studio.py；临时预览：python qlearning_studio.py --preview
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk, messagebox

from qlearning_core import Learner, WALL, GOAL, BAD, START, GAMMA, ARROWS, ACTION_NAMES, coordinate, terminal


THEMES = {
    'light': dict(bg='#F3F6FB', panel='#FFFFFF', ink='#172B46', muted='#53657E', line='#DFE6EF',
                  primary='#244EBA', soft='#EDF2FF', positive='#16785E', negative='#B64F65',
                  gold='#B67A24', purple='#7863BA', wall='#D9E1EA', shadow='#E8EDF5'),
    'dark': dict(bg='#101923', panel='#192635', ink='#EDF3FC', muted='#ACBDD2', line='#324459',
                 primary='#A6C0FF', soft='#263B58', positive='#70D9B7', negative='#F09CAB',
                 gold='#E9B56B', purple='#B7A3EE', wall='#3C4F62', shadow='#0D151E'),
}


def blend(bg, fg, amount):
    a = [int(bg[i:i+2], 16) for i in (1, 3, 5)]
    b = [int(fg[i:i+2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(x+(y-x)*amount):02x}' for x, y in zip(a, b))


def rounded(canvas, x, y, w, h, radius=16, **kwargs):
    r = min(radius, w/2, h/2)
    points = (x+r,y, x+w-r,y, x+w,y, x+w,y+r, x+w,y+h-r, x+w,y+h,
              x+w-r,y+h, x+r,y+h, x,y+h, x,y+h-r, x,y+r, x,y)
    return canvas.create_polygon(points, smooth=True, splinesteps=20, **kwargs)


class Studio:
    """只负责呈现、交互和调度。所有学习更新均由原 Learner.step() 执行。"""
    def __init__(self, root, args):
        self.root, self.args = root, args
        root.tk.call('tk', 'scaling', 4/3)
        self.dpi = root.winfo_fpixels('1i')
        if os.name == 'nt':
            try:
                self.dpi = ctypes.windll.user32.GetDpiForWindow(root.winfo_id()) or 96
            except AttributeError:
                pass
        self.base_scale = min(1.25, max(1.0, self.dpi / 144))
        self.viewport_scale = 1.0
        self._native_scale = None
        self.fullscreen = False
        self.large = False
        self.theme = args.theme
        self.model = Learner()
        self.playing = False
        self.job = self.motion_job = self.resize_job = None
        self.repaint_job = None
        self._paint_signature = None
        self.motion = None
        self.batch_target = None
        self.batch_count = 0
        self.selected = START
        self.view = 'step'
        self.undo_snapshot = None
        self.parameter_window = None
        self.history_event = True
        self.alpha = tk.DoubleVar(value=.15)
        self.epsilon = tk.DoubleVar(value=.25)
        self.speed = tk.IntVar(value=400)
        self.arrows = tk.BooleanVar(value=True)
        self.trail = tk.BooleanVar(value=True)
        self.reduced_motion = tk.BooleanVar(value=args.reduced_motion)
        self.status = '已载入 120 回合示例，单步观察下一次更新'
        restored = False
        if not args.preview:
            try:
                data = json.loads(args.state_file.read_text(encoding='utf8'))
                self.model.restore(data['model'])
                ui = data.get('ui', {})
                self.speed.set(max(50, min(1200, int(ui.get('speed', 400)))))
                self.arrows.set(bool(ui.get('arrows', True)))
                self.trail.set(bool(ui.get('trail', True)))
                self.status = '已恢复 Studio 上次实验；右侧保留上次更新样本'
                restored = True
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError, KeyError):
                self.model.reset()
                self.status = '上次 Studio 状态无法恢复，已载入新的示例'
        if not restored:
            self.model.pretrain(120)
        self.alpha.set(self.model.alpha)
        self.epsilon.set(self.model.epsilon)
        self.initial_sample_label = '上次实验最后一步 · 历史样本' if restored else '预训练最后一步 · 历史样本'
        root.title('Q-learning Studio · 动作价值实验台')
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f'{min(1500, screen_w-80)}x{min(1000, screen_h-100)}')
        root.minsize(min(1040, screen_w-80), min(640, screen_h-100))
        self.surface = tk.Canvas(root, highlightthickness=0)
        self.surface.pack(fill='both', expand=True)
        # 原生子控件归属于背景画布，移动/缩放时由同一父窗口重绘遮挡区域。
        self.map = tk.Canvas(self.surface, highlightthickness=2, takefocus=True)
        self.detail = tk.Canvas(self.surface, highlightthickness=0)
        self.header_controls = tk.Frame(self.surface)
        self.theme_button = self.button(self.header_controls, '深色模式', self.toggle_theme)
        self.theme_button.pack(side='left', padx=4)
        self.large_button = self.button(self.header_controls, '课堂大字', self.toggle_large)
        self.large_button.pack(side='left', padx=4)
        self.fullscreen_button = self.button(self.header_controls, '全屏 F11', self.toggle_fullscreen)
        self.fullscreen_button.pack(side='left', padx=4)
        self.button(self.header_controls, '使用说明', self.help).pack(side='left', padx=4)
        self.tabs = tk.Frame(self.surface)
        self.step_tab = self.button(self.tabs, '更新过程', lambda: self.set_view('step'))
        self.step_tab.pack(side='left', padx=(0, 8))
        self.curve_tab = self.button(self.tabs, '学习曲线', lambda: self.set_view('curve'))
        self.curve_tab.pack(side='left')
        self.controls = tk.Frame(self.surface)
        self.step_button = self.button(self.controls, '单步执行 →', self.single, primary=True)
        self.play_button = self.button(self.controls, '连续训练', self.toggle_play)
        self.reset_button = self.button(self.controls, '从零开始', self.reset)
        self.undo_button = self.button(self.controls, '撤销清空', self.undo)
        self.batch100 = self.button(self.controls, '+100 回合', lambda: self.fast(100))
        self.batch1000 = self.button(self.controls, '+1000 回合', lambda: self.fast(1000))
        self.params_button = self.button(self.controls, '实验参数', self.parameters)
        for button in (self.step_button, self.play_button, self.reset_button, self.undo_button,
                       self.batch100, self.batch1000, self.params_button):
            button.pack(side='left', padx=4)
        self.map.bind('<Button-1>', self.inspect)
        self.map.bind('<Configure>', lambda e: self.draw_map())
        self.detail.bind('<Configure>', lambda e: self.draw_detail())
        self.map.bind('<Return>', lambda e: self.inspect_selected())
        for key, action in (('Up', 0), ('Right', 1), ('Down', 2), ('Left', 3)):
            self.map.bind('<'+key+'>', lambda e, a=action: self.select_direction(a))
        self.map.bind('<FocusIn>', lambda e: self.draw_map())
        self.map.bind('<FocusOut>', lambda e: self.draw_map())
        root.bind('<Configure>', self.queue_layout)
        root.bind('<Control-Return>', lambda e: self.single())
        root.bind('<F11>', lambda e: self.toggle_fullscreen())
        root.bind('<Escape>', self.escape)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.apply_theme()
        self.layout()

    @property
    def scale(self):
        return self.base_scale * self.viewport_scale * (1.15 if self.large else 1)

    def font(self, size=16, bold=False, numeric=False, scale=None):
        return ('Consolas' if numeric else 'Microsoft YaHei UI', -round(size*(self.scale if scale is None else scale)),
                'bold' if bold else 'normal')

    def button(self, parent, text, command, primary=False):
        b = tk.Button(parent, text=text, command=command, font=self.font(15, primary),
                      relief='flat', bd=0, padx=14, pady=10, cursor='hand2', takefocus=True,
                      highlightthickness=2)
        b.primary = primary
        b.bind('<FocusIn>', lambda e: b.configure(highlightbackground=self.c['primary']))
        b.bind('<FocusOut>', lambda e: b.configure(highlightbackground=self.c['panel']))
        return b

    def apply_theme(self):
        self.c = c = THEMES[self.theme]
        self.root.configure(bg=c['bg'])
        self.surface.configure(bg=c['bg'])
        self.map.configure(bg=c['panel'], highlightbackground=c['panel'], highlightcolor=c['primary'])
        self.detail.configure(bg=c['panel'])
        for parent in (self.header_controls, self.tabs, self.controls):
            parent.configure(bg=c['bg'] if parent == self.header_controls else c['panel'])
            for b in parent.winfo_children():
                active = getattr(b, 'primary', False)
                b.configure(bg=c['primary'] if active else c['panel'],
                            fg=c['panel'] if active else c['ink'],
                            activebackground=c['soft'], activeforeground=c['ink'],
                            disabledforeground=c['muted'], highlightbackground=c['panel'],
                            font=self.font(15, active))
        self.theme_button.configure(text='浅色模式' if self.theme == 'dark' else '深色模式')
        self.large_button.configure(text='标准字号' if self.large else '课堂大字')
        if self.parameter_window is not None:
            self.parameter_window.destroy()
            self.parameter_window = None
        self.refresh_controls()

    def queue_layout(self, event=None):
        if event is not None and event.widget != self.root:
            return
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(30, self.layout)

    def text(self, cv, x, y, text, size=16, color=None, bold=False, anchor='nw', numeric=False, **kw):
        return cv.create_text(x, y, text=text, anchor=anchor, fill=color or self.c['ink'],
                              font=self.font(size, bold, numeric), **kw)

    def layout(self):
        self.resize_job = None
        if not self.root.winfo_exists():
            return
        w, h = self.root.winfo_width(), self.root.winfo_height()
        if w < 100:
            return
        # 根据窗口而非启动时的 DPI 单独定字号；高度不足时不盲目放大。
        self.viewport_scale = max(1.0, min(1.8, w/1500, h/860))
        s, c = self.scale, self.c
        unit = s/self.base_scale
        if self._native_scale != s:
            for parent in (self.header_controls, self.tabs, self.controls):
                for button in parent.winfo_children():
                    button.configure(font=self.font(15, getattr(button, 'primary', False)))
            self._native_scale = s
        self.surface.delete('all')
        cv = self.surface
        margin = round(24*unit)
        compact = h/unit < 830 or self.large or self.view == 'curve'
        header_h = round(64*unit)
        rounded(cv, margin, 17*unit, 36*unit, 36*unit, 10*unit, fill=c['primary'], outline='')
        self.text(cv, margin+18*unit, 35*unit, 'Q', 22, c['panel'], True, anchor='center', numeric=True)
        self.text(cv, margin+50*unit, 17*unit, 'Q / STUDIO', 19, bold=True)
        self.text(cv, margin+50*unit, 43*unit, '强化学习 · 动作价值实验台', 11, c['muted'])
        for button in self.header_controls.winfo_children():
            button.configure(padx=round(10*unit), pady=round(8*unit))
        self.header_controls.place(relx=1, x=-margin, y=14*unit, anchor='ne')
        cv.create_line(margin, header_h+6, w-margin, header_h+6, fill=c['line'])
        if not compact:
            self.text(cv, margin, 90*unit, '让每一次选择，都留下学习的痕迹。', 25, bold=True)
            self.text(cv, w-margin, 103*unit, 'Q-LEARNING  /  4 × 3 GRIDWORLD', 11, c['muted'], anchor='ne')
        stats_y = (141 if not compact else 76)*unit
        stats_h = (77 if not compact else 58)*unit
        rounded(cv, margin, stats_y, w-2*margin, stats_h, 14, fill=c['panel'], outline=c['line'])
        values = (f'{self.model.episodes:,}', f'{self.model.steps:,}', f'{self.model.rmse():.3f}', f'{self.model.matches()} / 9')
        labels = ('完成回合', '累计步数', '价值误差 RMSE', '参考动作匹配')
        hints = ('每到达终点或截断记一回合', '每一步只更新一个 Q 值', '对照同环境最优价值 · 越低越好', '9 个非终止格子 · 越高越好')
        for i in range(4):
            x = margin + i*(w-2*margin)/4
            if i:
                cv.create_line(x, stats_y+15, x, stats_y+stats_h-15, fill=c['line'])
            self.text(cv, x+20*unit, stats_y+(9 if not compact else 3)*unit, labels[i], 11, c['muted'])
            self.text(cv, x+20*unit, stats_y+(29 if not compact else 23)*unit, values[i], 24 if not compact else 18, bold=True, numeric=True)
            if not compact and w > 1300 and self.scale < 1.3:
                self.text(cv, x+140*unit, stats_y+40*unit, hints[i], 10, c['muted'])
        toolbar_h = 100*unit
        main_y = stats_y + stats_h + (14 if compact else 18)*unit
        main_h = h - main_y - toolbar_h - 28*unit
        gap = 18*unit
        available = w-2*margin-gap
        # 曲线获得更宽的空间；移除原先 490px 的硬上限。
        left_w = available*(.44 if self.view == 'curve' else .52)
        right_w = available-left_w
        right_x = margin+left_w+gap
        self.map_rect = (margin, main_y, left_w, main_h)
        self.detail_rect = (right_x, main_y, right_w, main_h)
        for x, width in ((margin, left_w), (right_x, right_w)):
            rounded(cv, x, main_y+3, width, main_h, 18, fill=c['shadow'], outline='')
            rounded(cv, x, main_y, width, main_h, 18, fill=c['panel'], outline=c['line'])
        self.text(cv, margin+20*unit, main_y+16*unit, '动作价值地图', 17, bold=True)
        self.text(cv, margin+left_w-20*unit, main_y+19*unit, '当前 '+coordinate(self.model.agent), 13, c['muted'], anchor='ne')
        map_top, map_bottom = (46, 54) if compact else (54, 70)
        self.map.place(x=margin+14*unit, y=main_y+map_top*unit, width=left_w-28*unit, height=max(100, main_h-(map_top+map_bottom)*unit))
        legend_y = main_y+main_h-(43 if compact else 51)*unit
        for i,(name,col) in enumerate((('正 Q 值',c['positive']),('负 Q 值',c['negative']),('智能体 / 轨迹',c['gold']))):
            x = margin+22*unit+i*min(150*unit, (left_w-45*unit)/3)
            cv.create_oval(x,legend_y+6*unit,x+8*unit,legend_y+14*unit,fill=col,outline='')
            self.text(cv,x+16*unit,legend_y,name,11,c['muted'])
        selected = self.selected
        detail = '  '.join(f'{ARROWS[a]} {v:.2f}' for a,v in enumerate(self.model.q[selected]))
        self.text(cv, margin+20*unit, main_y+main_h-22*unit, f'选中 {coordinate(selected)}   {detail}', 11, c['muted'])
        self.tabs.place(x=right_x+16*unit, y=main_y+8*unit)
        self.detail.place(x=right_x+20*unit,y=main_y+64*unit,width=right_w-40*unit,height=max(100,main_h-82*unit))
        self.footer_y = h-toolbar_h-10*unit
        rounded(cv,margin,self.footer_y,w-2*margin,toolbar_h,16,fill=c['panel'],outline=c['line'])
        # 小窗口或大字号下仅压缩按钮留白，不缩小正文。
        for b in self.controls.winfo_children():
            b.configure(padx=round((8 if w/unit < 1250 or self.large else 14)*unit), pady=round(8*unit))
        self.controls.place(x=margin+10*unit,y=self.footer_y+8*unit)
        self.text(cv,margin+20*unit,h-28*unit,self.status,11,c['muted'],width=w-2*margin-30*unit)
        self.refresh_controls()
        self.draw_map()
        self.draw_detail()
        signature=(w,h,self.view,self.large,self.theme)
        if signature != self._paint_signature:
            self._paint_signature=signature
            if self.repaint_job is not None:self.root.after_cancel(self.repaint_job)
            self.repaint_job=self.root.after_idle(self.repaint)

    def repaint(self):
        """几何变更后刷新整个原生窗口，清除 Windows 子窗口移动留下的残影。"""
        self.repaint_job=None
        if os.name=='nt':
            try:
                redraw=ctypes.windll.user32.RedrawWindow
                redraw.argtypes=(ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint)
                # INVALIDATE | ERASE | ALLCHILDREN | UPDATENOW，仅处理本程序窗口。
                redraw(ctypes.c_void_p(self.root.winfo_id()),None,None,0x185)
            except (AttributeError,OSError):
                self.surface.configure(bg=self.c['bg'])

    def refresh_controls(self):
        self.play_button.configure(text='停止批量' if self.batch_target is not None else '暂停训练' if self.playing else '连续训练')
        self.undo_button.configure(state='normal' if self.undo_snapshot is not None else 'disabled')
        self.step_tab.configure(bg=self.c['soft'] if self.view=='step' else self.c['panel'], fg=self.c['primary'] if self.view=='step' else self.c['muted'])
        self.curve_tab.configure(bg=self.c['soft'] if self.view=='curve' else self.c['panel'], fg=self.c['primary'] if self.view=='curve' else self.c['muted'])

    def draw_map(self, progress=1):
        cv, c, m = self.map, self.c, self.model
        cv.delete('all')
        w,h = cv.winfo_width(),cv.winfo_height()
        if w < 30 or h < 30:
            return
        # 给地图设合理上限，留出讲解空间，不随全屏无限膨胀。
        cell_limit = (115 if self.view == 'curve' else 140)*self.scale
        cell = min((w-34)/4, (h-24)/3, cell_limit)
        ox,oy = (w-cell*4)/2+5,(h-cell*3)/2-6
        self.geometry = cell,ox,oy
        center = lambda state:(ox+(state%4+.5)*cell,oy+(state//4+.5)*cell)
        def marker_center(state):
            cx,cy=center(state)
            return cx,cy+(cell*.32 if terminal(state) else 0)
        for state in range(12):
            x,y=ox+state%4*cell,oy+state//4*cell
            cx,cy=center(state)
            if state==WALL:
                cv.create_rectangle(x+1,y+1,x+cell-1,y+cell-1,fill=c['wall'],outline='')
                for d in range(0,int(cell*2),12):
                    cv.create_line(x+max(0,d-cell),y+min(cell,d),x+min(cell,d),y+max(0,d-cell),fill=blend(c['wall'],c['muted'],.15))
                self.text(cv,cx,cy,'障碍',13,c['muted'],anchor='center')
            elif terminal(state):
                col=c['positive' if state==GOAL else 'negative']
                cv.create_rectangle(x+1,y+1,x+cell-1,y+cell-1,fill=blend(c['panel'],col,.12),outline='')
                self.text(cv,cx,cy-10,'+1' if state==GOAL else '−1',25,col,True,anchor='center',numeric=True)
                self.text(cv,cx,cy+21,'终止 · 额外奖励',10,c['muted'],anchor='center')
            else:
                corners=((x,y,x+cell,y),(x+cell,y,x+cell,y+cell),(x+cell,y+cell,x,y+cell),(x,y+cell,x,y))
                offsets=((0,-.33),(.30,0),(0,.33),(-.30,0))
                for a in range(4):
                    value=m.q[state][a]
                    fill=blend(c['panel'],c['positive' if value>=0 else 'negative'],min(.38,abs(value)*.45))
                    active=m.last and m.last['from_state']==state and m.last['a']==a
                    cv.create_polygon(cx,cy,*corners[a],fill=fill,outline=c['gold'] if active else c['line'],width=2 if active else 1)
                    dx,dy=offsets[a]
                    # 字号随格子可用宽度适配；等宽数字避免负号使四方向互相遮挡。
                    size=min(19,max(11,int(cell*.145/self.scale)))
                    self.text(cv,cx+dx*cell,cy+dy*cell,f'{value:.2f}',size,anchor='center',numeric=True)
                if self.arrows.get() and any(m.q[state]):
                    self.text(cv,cx,cy,ARROWS[m.greedy(state)],min(22,max(15,int(cell*.18/self.scale))),anchor='center')
            if state==self.selected:
                cv.create_rectangle(x+2,y+2,x+cell-2,y+cell-2,outline=c['primary'],width=2,dash=(4,4))
        text_items=[item for item in cv.find_all() if cv.type(item)=='text']
        if self.trail.get() and len(m.trail)>1:
            cv.create_line(*(v for state in m.trail for v in marker_center(state)),fill=blend(c['panel'],c['gold'],.35),width=3)
            for item in text_items:cv.tag_raise(item)
        px,py=marker_center(m.agent)
        if self.motion is not None:
            start,end=(marker_center(state) for state in self.motion)
            t=progress*progress*(3-2*progress)
            px,py=(start[i]+(end[i]-start[i])*t for i in (0,1))
        radius=max(6,cell*.085)
        cv.create_oval(px-radius*1.8,py-radius*1.8,px+radius*1.8,py+radius*1.8,fill=blend(c['panel'],c['gold'],.18),outline='')
        cv.create_oval(px-radius,py-radius,px+radius,py+radius,fill=c['gold'],outline=c['panel'],width=2)
        for col in range(4):
            self.text(cv,ox+(col+.5)*cell,oy+3*cell+11,col+1,10,c['muted'],anchor='center',numeric=True)
        for row in range(3):
            self.text(cv,ox-12,oy+(row+.5)*cell,3-row,10,c['muted'],anchor='center',numeric=True)

    def draw_detail(self):
        cv,c,m=self.detail,self.c,self.model
        cv.delete('all')
        w,h=cv.winfo_width(),cv.winfo_height()
        if w<30 or h<30:return
        if self.view=='curve':
            s=self.scale
            short = h < 450*s
            self.text(cv,0,0,'价值误差，正在如何变化？',16 if short else 19,bold=True)
            self.text(cv,0,(30 if short else 34)*s,'对照同一环境的值迭代解，越低越接近。',11 if short else 12,c['muted'],width=w)
            chart_y=(54 if short else 68)*s
            foot_h=(40 if short else 62)*s
            self.chart(cv,0,chart_y,w,max(90,h-chart_y-foot_h))
            if not short:
                self.text(cv,0,h-52*s,'RMSE 在 9 个非终止状态上计算。',12,c['muted'],width=w)
            self.text(cv,0,h-(24 if short else 28)*s,'固定学习率下曲线可能波动，不代表每回合都改善。',11,c['muted'],width=w)
            return
        e=m.last
        small=h<max(450, 430*self.scale+30)
        unit=self.scale
        if e is None:
            s=self.scale
            short=h<330*s
            title=self.text(cv,0,8*s,'从一次选择开始。',18 if short else 24,bold=True)
            description_y=cv.bbox(title)[3]+10*s
            description=self.text(cv,0,description_y,'点击「单步执行」，观察一次动作与 Q 更新。' if short else
                                  '点击「单步执行」，观察动作、奖励和 Q 值如何一起改变。',
                                  12 if short else 15,c['muted'],width=w-8)
            box_y=cv.bbox(description)[3]+14*s
            rounded(cv,0,box_y,w,min(110*s,h-box_y-4*s),14,fill=c['soft'],outline='')
            formula=self.text(cv,14*s,box_y+12*s,'Q ← 旧值 + α × (目标 − 旧值)',
                              13 if short else 15,c['primary'],width=w-28*s)
            self.text(cv,14*s,cv.bbox(formula)[3]+10*s,'当前所有 Q 值为 0',12 if short else 14,c['muted'])
            return
        if small:
            self.draw_compact_step(cv,w,h,e)
            return
        tag=self.initial_sample_label if self.history_event else f'刚刚完成 · 第 {m.steps:,} 步'
        self.text(cv,0,0,tag,11,c['muted'])
        y=30 if small else 42
        self.text(cv,0,y,'01',12,c['primary'],True,numeric=True)
        self.text(cv,34*unit,y-2,'选择动作，接收反馈',16,bold=True)
        y+=30*unit
        self.text(cv,0,y,f"{coordinate(e['from_state'])}   {ARROWS[e['a']]}   {coordinate(e['to'])}",20,bold=True,numeric=True)
        self.text(cv,w,y+4,'探索' if e['explore'] else '利用',11,c['primary'],anchor='ne')
        y+=34*unit
        actual='发生侧滑，实际向'+ACTION_NAMES[e['actual']] if e['actual']!=e['a'] else '按意图方向移动'
        if e['to']==e['from_state']:actual+=' · 碰壁原地停留'
        if e['terminal']:actual+=' · 本回合结束'
        self.text(cv,0,y,actual,11,c['muted'],width=w)
        y+=37*unit if not small else 28*unit
        cv.create_line(0,y,w,y,fill=c['line'])
        y+=14*unit
        self.text(cv,0,y,'02',12,c['primary'],True,numeric=True)
        self.text(cv,34*unit,y-2,'计算学习目标',16,bold=True)
        y+=29*unit
        self.text(cv,0,y,f"{e['r']:.2f} + {GAMMA:.2f} × {e['next_max']:.3f} = {e['target']:.3f}",15,numeric=True)
        y+=28*unit
        self.text(cv,0,y,'终止状态：后续价值取 0' if e['terminal'] else '奖励 r + 折扣 γ × 下一状态最大 Q',11,c['muted'])
        y+=35*unit if not small else 26*unit
        cv.create_line(0,y,w,y,fill=c['line'])
        y+=14*unit
        self.text(cv,0,y,'03',12,c['primary'],True,numeric=True)
        self.text(cv,34*unit,y-2,'更新所选动作的价值',16,bold=True)
        y+=29*unit
        self.text(cv,0,y,'旧 Q + 本次 α ×（目标 − 旧 Q）',12,c['muted'])
        y+=24*unit
        self.text(cv,0,y,f"{e['old']:.3f} + {e['alpha']:.2f} × ({e['target']:.3f} − {e['old']:.3f})",13,numeric=True)
        y+=33*unit
        rounded(cv,0,y,w,70*unit,14,fill=c['soft'],outline='')
        self.text(cv,16,y+12*unit,'新的 Q 值',11,c['primary'])
        self.text(cv,16,y+32*unit,f"{e['value']:.4f}",26,c['primary'],True,numeric=True)
        self.text(cv,w-16,y+40*unit,f"{e['value']-e['old']:+.4f}",12,c['primary'],anchor='ne',numeric=True)

    def draw_compact_step(self,cv,w,h,e):
        """低高度时保留三个完整步骤，减少间隔和重复文案。"""
        row=h/10.6
        tag='预训练历史样本' if self.history_event else f'刚完成 · 第 {self.model.steps:,} 步'
        self.text(cv,0,0,tag,10,self.c['muted'])
        self.text(cv,0,row*.9,'01 选择动作与环境反馈',13,self.c['primary'],True)
        self.text(cv,0,row*1.8,f"{coordinate(e['from_state'])} {ARROWS[e['a']]} {coordinate(e['to'])}",18,bold=True,numeric=True)
        desc=('探索' if e['explore'] else '利用')+' · '+('发生侧滑' if e['actual']!=e['a'] else '按意图移动')
        if e['terminal']:desc+=' · 回合终止'
        self.text(cv,0,row*2.8,desc,11,self.c['muted'])
        self.text(cv,0,row*3.9,'02 目标 = 奖励 + γ × 后续价值',13,self.c['primary'],True)
        self.text(cv,0,row*4.8,f"{e['r']:.2f} + {GAMMA:.2f} × {e['next_max']:.3f} = {e['target']:.3f}",13,numeric=True)
        self.text(cv,0,row*5.7,'终止状态后续价值为 0' if e['terminal'] else '后续价值取下一状态最大 Q',11,self.c['muted'])
        self.text(cv,0,row*6.8,'03 旧 Q + 本次 α ×（目标 − 旧 Q）',13,self.c['primary'],True)
        self.text(cv,0,row*7.7,f"{e['old']:.3f} + {e['alpha']:.2f} × ({e['target']:.3f} − {e['old']:.3f})",12,numeric=True)
        y=row*8.7
        rounded(cv,0,y,w,h-y,12,fill=self.c['soft'],outline='')
        self.text(cv,12,y+12,'新 Q',12,self.c['primary'])
        result_size=min(23,max(16,int((h-y-12)/(1.35*self.scale))))
        self.text(cv,w-12,y+8,f"{e['value']:.4f}",result_size,self.c['primary'],True,anchor='ne',numeric=True)

    def chart(self,cv,x,y,w,h):
        c=self.c;history=self.model.history
        s=self.scale
        left_margin,right_margin=44*s,14*s
        top_margin,bottom_margin=12*s,32*s
        room_w=max(10,w-left_margin-right_margin)
        room_h=max(10,h-top_margin-bottom_margin)
        # 限定实际坐标绘图区为 1.8:1；不把宽窄差异直接拉伸到数据曲线上。
        plot_w=min(room_w,room_h*1.8)
        plot_h=plot_w/1.8
        left=x+left_margin+(room_w-plot_w)/2
        top=y+top_margin+(room_h-plot_h)/2
        right,bottom=left+plot_w,top+plot_h
        self.chart_plot_rect=(left,top,plot_w,plot_h)
        maximum=max([.8]+[p[1] for p in history])
        minx=history[0][0] if history else 0
        maxx=max(minx+1,history[-1][0] if history else 1)
        for i in range(3):
            value=maximum*i/2;py=bottom-value/maximum*(bottom-top)
            cv.create_line(left,py,right,py,fill=c['line'])
            self.text(cv,left-8*s,py,f'{value:.2f}',10,c['muted'],anchor='e',numeric=True)
        points=[(left+(a-minx)/(maxx-minx)*(right-left),bottom-b/maximum*(bottom-top)) for a,b in history]
        if len(points)>1:
            cv.create_polygon(left,bottom,*(v for p in points for v in p),right,bottom,fill=blend(c['panel'],c['purple'],.09),outline='')
            cv.create_line(*(v for p in points for v in p),fill=c['purple'],width=2)
        if points:
            a,b=points[-1];cv.create_oval(a-3,b-3,a+3,b+3,fill=c['purple'],outline=c['panel'])
        self.text(cv,left,bottom+12*s,str(minx),10,c['muted'],numeric=True)
        self.text(cv,right,bottom+12*s,f'{maxx} 回合',10,c['muted'],anchor='ne')

    def set_view(self,view):
        self.view=view;self.layout()

    def stop(self):
        self.playing=False;self.batch_target=None;self.motion=None
        for attr in ('job','motion_job'):
            value=getattr(self,attr)
            if value is not None:self.root.after_cancel(value);setattr(self,attr,None)

    def stop_with_status(self):
        self.stop();self.status='已暂停 · 可以检查格子或继续单步';self.layout()

    def take_step(self,animate=True):
        e=self.model.step()
        self.history_event=False
        self.status=f"已更新 {coordinate(e['from_state'])} 的「{ACTION_NAMES[e['a']]}」动作价值 · Ctrl+Enter 单步 / Esc 暂停"
        self.layout()
        if animate and not self.reduced_motion.get():
            self.motion=(e['from_state'],e['to'])
            if self.motion_job is not None:self.root.after_cancel(self.motion_job)
            start=time.perf_counter();duration=min(.21,self.speed.get()/1000*.7)
            def frame():
                self.motion_job=None;t=min(1,(time.perf_counter()-start)/duration)
                self.draw_map(t)
                if t<1:self.motion_job=self.root.after(16,frame)
                else:self.motion=None
            frame()

    def single(self):
        self.stop();self.take_step()

    def toggle_play(self):
        if self.playing or self.batch_target is not None:
            self.stop_with_status();return
        self.stop();self.playing=True
        def tick():
            self.job=None
            if not self.playing:return
            self.take_step();self.job=self.root.after(self.speed.get(),tick)
        tick()

    def fast(self,count):
        self.stop();self.batch_count=count;self.batch_target=self.model.episodes+count
        def chunk():
            self.job=None
            if self.batch_target is None:return
            for _ in range(256):
                if self.model.episodes>=self.batch_target:break
                self.model.step()
            self.history_event=False
            left=self.batch_target-self.model.episodes
            self.status=f'批量训练 +{count} 回合 · 剩余 {left} 回合 · 点击「停止批量」或按 Esc 中断'
            if left>0:self.job=self.root.after(1,chunk)
            else:
                self.batch_target=None;self.status=f'已完成 +{count} 回合；可单步检查下一次更新'
            self.layout()
        chunk()

    def reset(self):
        self.stop();self.undo_snapshot=copy.deepcopy(self.model.snapshot())
        self.undo_history_event=self.history_event
        self.model.reset();self.selected=START;self.history_event=False
        self.status='已从零开始；如需恢复刚才的实验，可点击「撤销清空」';self.layout()

    def undo(self):
        if self.undo_snapshot is None:return
        self.stop();self.model.restore(self.undo_snapshot);self.undo_snapshot=None
        self.alpha.set(self.model.alpha);self.epsilon.set(self.model.epsilon)
        self.history_event=self.undo_history_event
        self.status='已恢复清空前的实验';self.layout()

    def inspect(self,event):
        self.map.focus_set()
        cell,ox,oy=self.geometry
        col,row=math.floor((event.x-ox)/cell),math.floor((event.y-oy)/cell)
        if 0<=col<4 and 0<=row<3 and row*4+col!=WALL:
            self.selected=row*4+col;self.inspect_selected()

    def inspect_selected(self):
        state=self.selected
        self.status=coordinate(state)+(' 为终止格，不再选择动作' if terminal(state) else ' 的 Q 值：'+'  ·  '.join(f'{ARROWS[a]} {v:.3f}' for a,v in enumerate(self.model.q[state])))
        self.layout()

    def select_direction(self,a):
        row,col=divmod(self.selected,4)
        dr,dc=((-1,0),(0,1),(1,0),(0,-1))[a]
        row,col=row+dr,col+dc
        if 0<=row<3 and 0<=col<4 and row*4+col!=WALL:self.selected=row*4+col
        self.inspect_selected();return 'break'

    def parameters(self):
        if self.parameter_window is not None:
            self.parameter_window.lift();return
        win=tk.Toplevel(self.root);self.parameter_window=win
        win.title('实验参数 · Q-learning Studio');win.geometry(f'540x{min(640,self.root.winfo_screenheight()-120)}');win.resizable(False,False)
        win.configure(bg=self.c['panel']);win.transient(self.root)
        # 设置窗口使用自身的字号，不继承全屏主画面的巨幅放大比例。
        dialog_scale=self.base_scale*(1.15 if self.large else 1)
        def dialog_font(size=16,bold=False,numeric=False):
            return self.font(size,bold,numeric,scale=dialog_scale)
        def close():
            win.destroy();self.parameter_window=None
        win.protocol('WM_DELETE_WINDOW',close);win.bind('<Escape>',lambda e:close())
        tk.Label(win,text='调整下一步的学习方式',font=dialog_font(20,True),bg=self.c['panel'],fg=self.c['ink']).pack(anchor='w',padx=24,pady=(20,12))
        for name,var,lo,hi,res in (('学习率 α',self.alpha,.01,1,.01),('探索率 ε',self.epsilon,0,1,.05),('每步毫秒数',self.speed,50,1200,50)):
            row=tk.Frame(win,bg=self.c['panel']);row.pack(fill='x',padx=24,pady=7)
            tk.Label(row,text=name,font=dialog_font(15),bg=self.c['panel'],fg=self.c['ink']).pack(side='left')
            value=tk.Label(row,font=dialog_font(15,True,True),bg=self.c['panel'],fg=self.c['primary']);value.pack(side='right')
            def change(_,v=var,label=value):
                label.configure(text=f'{v.get():.2f}' if v!=self.speed else str(v.get()))
                self.model.alpha,self.model.epsilon=self.alpha.get(),self.epsilon.get()
            scale=tk.Scale(win,variable=var,from_=lo,to=hi,resolution=res,orient='horizontal',showvalue=False,
                           command=change,bg=self.c['panel'],troughcolor=self.c['soft'],highlightthickness=0,bd=0)
            scale.pack(fill='x',padx=24);change(None)
        for label,var in (('显示策略箭头',self.arrows),('显示本轮轨迹',self.trail),('减少移动动画',self.reduced_motion)):
            tk.Checkbutton(win,text=label,variable=var,font=dialog_font(14),command=self.layout,bg=self.c['panel'],
                           fg=self.c['ink'],selectcolor=self.c['panel'],activebackground=self.c['panel']).pack(anchor='w',padx=20,pady=3)
        tk.Label(win,text='环境固定：γ = 0.95 · 意图 80% / 两侧各 10%\n每步 −0.04，终点额外 ±1。旧事件保留当时的 α。',
                 font=dialog_font(11),bg=self.c['panel'],fg=self.c['muted'],justify='left').pack(anchor='w',padx=24,pady=14)

    def toggle_theme(self):
        self.theme='dark' if self.theme=='light' else 'light';self.apply_theme();self.layout()

    def toggle_large(self):
        self.large=not self.large;self.apply_theme();self.layout()

    def toggle_fullscreen(self):
        self.fullscreen=not self.fullscreen
        self.root.attributes('-fullscreen',self.fullscreen)
        self.fullscreen_button.configure(text='退出全屏' if self.fullscreen else '全屏 F11')
        self.queue_layout()
        return 'break'

    def escape(self,event=None):
        if self.fullscreen:
            return self.toggle_fullscreen()
        self.stop_with_status()
        return 'break'

    def help(self):
        messagebox.showinfo('如何观察一次学习',
            '1. 点击「从零开始」，清空 Q 表。\n2. 点击「单步执行」，观察意图、侧滑和奖励。\n3. 对照右侧三个步骤，理解目标值和更新。\n\n'
            '地图中的四个三角形依次表示上、右、下、左的 Q 值。\n点击格子，或聚焦地图后按方向键与 Enter，可检查数值。\n\n'
            '价值误差越低越接近值迭代参照；动作匹配不是训练准确率，初始并列动作也可能匹配。\n'
            'Ctrl+Enter：单步；F11：切换全屏。\nEsc：先退出全屏，窗口模式下暂停训练。',parent=self.root)

    def close(self):
        self.stop()
        if self.resize_job is not None:self.root.after_cancel(self.resize_job)
        if self.repaint_job is not None:self.root.after_cancel(self.repaint_job)
        if not self.args.preview:
            try:
                path=self.args.state_file;path.parent.mkdir(parents=True,exist_ok=True)
                data=dict(model=self.model.snapshot(),ui=dict(speed=self.speed.get(),arrows=self.arrows.get(),trail=self.trail.get()))
                temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf8');temp.replace(path)
            except (OSError,ValueError) as error:
                messagebox.showwarning('实验状态未保存',f'窗口即将关闭，但这次实验无法保存：\n{error}',parent=self.root)
        self.root.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true',help='临时预览，不读取或写入训练状态')
    parser.add_argument('--theme',choices=THEMES,default='light')
    parser.add_argument('--reduced-motion',action='store_true')
    parser.add_argument('--state-file',type=Path,default=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'QlearningLab'/'studio-state.json')
    args=parser.parse_args()
    if os.name=='nt':
        try:ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError,OSError):pass
    root=tk.Tk();Studio(root,args);root.mainloop()


if __name__=='__main__':main()
