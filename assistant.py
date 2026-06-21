import sys
import os
import time
import threading
import socket
from queue import Queue

# Rich components
from rich.console import Console, ConsoleDimensions
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.text import Text
from rich.markdown import Markdown

# Local imports
from audio_manager import AudioManager
from ollama_client import OllamaClient

# Set standard network timeout to prevent Google STT requests from hanging indefinitely
socket.setdefaulttimeout(7.0)

# Non-blocking terminal keyboard input helper for Linux
class KBHit:
    def __init__(self):
        import termios
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)
        
        # Set terminal to raw (non-canonical) and non-echo mode immediately
        new_settings = termios.tcgetattr(self.fd)
        # ICANON = 0 (non-canonical mode, keys registered instantly without Enter)
        # ECHO = 0 (do not echo typed characters back on screen)
        new_settings[3] = new_settings[3] & ~termios.ICANON & ~termios.ECHO
        termios.tcsetattr(self.fd, termios.TCSANOW, new_settings)

    def set_normal_term(self):
        import termios
        try:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)
        except Exception:
            pass

    def getch(self):
        # Stdin is already raw and non-canonical, read 1 character directly
        ch = sys.stdin.read(1)
        if ch == '\x1b':
            import select
            dr, _, _ = select.select([sys.stdin], [], [], 0.05)
            if dr:
                b1 = sys.stdin.read(1)
                if b1 == '[':
                    seq = '['
                    while True:
                        dr, _, _ = select.select([sys.stdin], [], [], 0.05)
                        if dr:
                            c = sys.stdin.read(1)
                            seq += c
                            if 0x40 <= ord(c) <= 0x7E:
                                break
                        else:
                            break
                    if seq == '[A': return 'UP'
                    if seq == '[B': return 'DOWN'
                    if seq == '[M':
                        # X11 mouse report has 3 trailing bytes
                        for _ in range(3):
                            dr, _, _ = select.select([sys.stdin], [], [], 0.05)
                            if dr: sys.stdin.read(1)
                elif b1 == 'O':
                    dr, _, _ = select.select([sys.stdin], [], [], 0.05)
                    if dr:
                        c = sys.stdin.read(1)
                        if c == 'A': return 'UP'
                        if c == 'B': return 'DOWN'
            
            # Flush any remaining chars to avoid leaking into hotkeys
            while True:
                dr, _, _ = select.select([sys.stdin], [], [], 0.01)
                if dr: sys.stdin.read(1)
                else: break
                
            return '' # Return empty string to ignore other sequences
        return ch

    def kbhit(self):
        import select
        dr, dw, de = select.select([sys.stdin], [], [], 0)
        return len(dr) > 0

class SafeConsole(Console):
    @property
    def size(self):
        width, height = super().size
        # Trick Rich into thinking the terminal is 2 columns narrower
        safe_width = max(10, width - 2)
        # Force safe_width to be even to prevent 1-pixel rounding gaps in 50/50 Layout splits
        if safe_width % 2 != 0:
            safe_width -= 1
        return ConsoleDimensions(safe_width, height)

class InterviewAssistant:
    def __init__(self, model="qwen2.5-coder:7b-instruct"):
        self.console = SafeConsole()
        self.kb = None
        
        # Core Clients
        self.ollama = OllamaClient(model=model)
        self.audio = None
        
        # State Variables
        self.transcript_history = []  # List of tuples: (speaker, text)
        self.partial_transcripts = {} # Dict tracking in-progress speech
        self.answer_text = ""
        self.thinking_status = False
        self.auto_answer = True
        self.running = True
        self.answer_scroll_offset = 0
        
        # Thread safety
        self.lock = threading.Lock()
        self.answer_thread = None

        # Caching variables for rendering optimization
        self.last_transcript_len = -1
        self.last_partials_hash = None
        self.last_answer_text = None
        self.last_thinking_status = None
        self.last_auto_answer = None
        self.last_console_w = -1
        self.last_console_h = -1
        self.last_answer_scroll = 0
        
        self.cached_header = None
        self.cached_left = None
        self.cached_right = None
        self.cached_footer = None

    def on_transcription_received(self, speaker, text, is_final=True):
        """
        Callback triggered by the audio manager when speech is transcribed.
        """
        with self.lock:
            if not is_final:
                self.partial_transcripts[speaker] = text
                self.last_transcript_len = -1 # Force UI redraw
                return
                
            self.partial_transcripts.pop(speaker, None)
            self.transcript_history.append((speaker, text))
            
            # Check for questions if auto-answer is enabled
            if self.auto_answer and speaker == "Interviewer":
                if self.is_question(text):
                    self.trigger_answer()

    def is_question(self, text):
        text_lower = text.lower().strip()
        if text_lower.endswith("?"):
            return True
        question_words = [
            "what is", "how do we", "how does", "why does", "explain", "describe", 
            "tell me", "write a", "implement", "difference between", "can you", 
            "what are the", "give me an example"
        ]
        for kw in question_words:
            if kw in text_lower:
                return True
        return False

    def trigger_answer(self):
        """
        Spins up a background thread to get the answer from Ollama.
        """
        if self.thinking_status:
            return  # Already generating an answer
            
        self.thinking_status = True
        self.answer_text = "Thinking..."
        
        self.answer_thread = threading.Thread(target=self._generate_answer_worker, daemon=True)
        self.answer_thread.start()

    def _generate_answer_worker(self):
        # Format transcript lines
        formatted_history = []
        with self.lock:
            # Send the last 8 turns of dialogue for prompt context
            for speaker, text in self.transcript_history[-8:]:
                formatted_history.append(f"[{speaker}]: {text}")
                
        # Call Ollama stream
        self.answer_text = ""
        stream = self.ollama.generate_answer_stream(formatted_history)
        for chunk in stream:
            with self.lock:
                self.answer_text += chunk
                
        with self.lock:
            self.thinking_status = False

    def build_layout(self):
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
            Layout(name="footer", size=3)
        )
        layout["body"].split_row(
            Layout(name="dialogue", ratio=1),
            Layout(name="answer", ratio=1)
        )
        return layout

    def cap_content(self, content, width, height, scroll_to_bottom=False, is_answer=False):
        from rich.console import Console
        from rich.segment import Segment
        from rich.style import Style
        
        # Render the Rich content to a virtual console of the exact panel width
        # We do NOT use capture() because it redirects sys.stdout and breaks the Live background thread
        cap_console = Console(width=width, force_terminal=True, color_system=self.console.color_system)
        options = cap_console.options
        lines = cap_console.render_lines(content, options)
        
        if len(lines) > height:
            if scroll_to_bottom:
                # Show the last 'height' lines to scroll naturally
                lines = lines[-height:]
            elif is_answer:
                max_scroll = len(lines) - height
                if self.thinking_status:
                    self.answer_scroll_offset = max_scroll
                    
                actual_offset = max(0, min(max_scroll, self.answer_scroll_offset))
                self.answer_scroll_offset = actual_offset
                lines = lines[actual_offset : actual_offset + height]
            else:
                # Show the first 'height - 1' lines and add a truncation warning
                lines = lines[:height - 1]
                lines.append([Segment("... (more text below: make terminal taller to view) ...", Style(dim=True))])
                
        # Return a custom renderable that just yields the segments
        class RenderLines:
            def __rich_console__(self, console, options):
                for i, line in enumerate(lines):
                    yield from line
                    if i < len(lines) - 1:
                        yield Segment.line()
                        
        return RenderLines()

    def update_layout(self, layout):
        # Query console dimensions dynamically
        console_w = self.console.width
        console_h = self.console.height
        
        # Check if size changed
        size_changed = (console_w != self.last_console_w or console_h != self.last_console_h)
        
        if size_changed:
            self.last_console_w = console_w
            self.last_console_h = console_h
            
        # Calculate heights
        # We use console_h - 8 to leave a 2-line safety margin at the bottom of the screen to prevent scrolls
        body_h = max(2, console_h - 8)
        
        # Both panels now use the full body height
        dialogue_content_h = max(1, body_h - 2)
        answer_content_h = max(1, body_h - 2)
        
        # Split body width horizontally (ratio 1:1)
        # console_w is already narrowed by SafeConsole
        left_w = console_w // 2
        right_w = console_w - left_w
        
        # Panel content width (subtract 4 to be 100% safe from wrapping issues)
        dialogue_content_w = max(10, left_w - 4)
        answer_content_w = max(10, right_w - 4)

        # 1. Update Header (only if size or status changed)
        status_changed = (self.thinking_status != self.last_thinking_status or self.auto_answer != self.last_auto_answer)
        if status_changed or size_changed or not self.cached_header:
            self.last_thinking_status = self.thinking_status
            self.last_auto_answer = self.auto_answer
            
            status_text = "[bold yellow]● Thinking...[/]" if self.thinking_status else "[bold green]● Listening...[/]"
            auto_text = "[bold green]ENABLED[/]" if self.auto_answer else "[bold red]DISABLED[/]"
            header_text = Text.from_markup(
                f"[bold cyan]ANTIGRAVITY INTERVIEW ASSISTANT[/]  |  "
                f"Model: [bold magenta]{self.ollama.model}[/]  |  "
                f"Status: {status_text}  |  "
                f"Auto-Answer: {auto_text}"
            )
            self.cached_header = Panel(header_text, border_style="cyan", title="System Status", title_align="left")
            
        layout["header"].update(self.cached_header)

        # 2. Update Dialogue Panel
        with self.lock:
            transcript_len = len(self.transcript_history)
            partials = dict(self.partial_transcripts)
            
        partials_hash = hash(frozenset(partials.items()))
        transcript_changed = (transcript_len != self.last_transcript_len or partials_hash != self.last_partials_hash)
        
        if transcript_changed or size_changed or not self.cached_left:
            self.last_transcript_len = transcript_len
            self.last_partials_hash = partials_hash
            
            transcript_widget = Text()
            with self.lock:
                # Render all history, capping function will automatically crop to show the bottom-most fit
                for speaker, text in self.transcript_history:
                    if speaker == "You":
                        transcript_widget.append("[You]: ", style="bold green")
                        transcript_widget.append(f"{text}\n\n", style="bright_green")
                    elif speaker == "Interviewer":
                        transcript_widget.append("[Interviewer]: ", style="bold yellow")
                        transcript_widget.append(f"{text}\n\n", style="bright_yellow")
                    else:
                        transcript_widget.append(f"[{speaker}]: ", style="bold dim")
                        transcript_widget.append(f"{text}\n\n", style="dim")
                        
                # Render active partials
                for speaker, text in partials.items():
                    if speaker == "You":
                        transcript_widget.append("[You]: ", style="bold green")
                        transcript_widget.append(f"{text} ⋯\n\n", style="dim green italic")
                    elif speaker == "Interviewer":
                        transcript_widget.append("[Interviewer]: ", style="bold yellow")
                        transcript_widget.append(f"{text} ⋯\n\n", style="dim yellow italic")
            
            capped_transcript = self.cap_content(transcript_widget, width=dialogue_content_w, height=dialogue_content_h, scroll_to_bottom=True)
            self.cached_left = Panel(capped_transcript, title="Live Dialogue Transcript", border_style="yellow", padding=0)
            
        layout["dialogue"].update(self.cached_left)

        # 3. Update Answer Panel
        with self.lock:
            answer_text = self.answer_text
            
        answer_changed = (answer_text != self.last_answer_text or self.answer_scroll_offset != self.last_answer_scroll)
        if answer_changed or size_changed or not self.cached_right:
            self.last_answer_text = answer_text
            self.last_answer_scroll = self.answer_scroll_offset
            
            answer_content = answer_text if answer_text else "*Waiting for a question...*"
            markdown_answer = Markdown(answer_content)
            
            capped_answer = self.cap_content(markdown_answer, width=answer_content_w, height=answer_content_h, is_answer=True)
            self.cached_right = Panel(capped_answer, title="Qwen 2.5 Suggested Answer (AI Engineer Context)", border_style="green", padding=0)
            
        layout["answer"].update(self.cached_right)

        # 4. Update Footer Controls (only if size changed or first run)
        if size_changed or not self.cached_footer:
            controls = Text.from_markup(
                "Controls:  [bold white][SPACE][/] Force Answer  |  "
                "[bold white][T][/] Toggle Auto-Answer  |  "
                "[bold white][C][/] Clear Dashboard  |  "
                "[bold white][Ctrl+C][/] / [bold white][Q][/] Quit"
            )
            self.cached_footer = Panel(controls, border_style="dim")
            
        layout["footer"].update(self.cached_footer)

    def start(self):
        # 1. Initialize keyboard raw mode
        try:
            self.kb = KBHit()
        except Exception as e:
            self.console.print(f"[bold red]Error initializing keyboard reader: {e}[/]")
            return

        try:
            # 2. Check Ollama Service
            self.console.print("[yellow]Connecting to local Ollama service...[/]")
            if not self.ollama.check_connection():
                self.console.print("[bold red]Error: Could not connect to local Ollama instance. Please run `ollama serve` and make sure it is running.[/]")
                return

            # 3. Initialize Audio
            self.console.print("[yellow]Initializing audio device monitoring (via parec)...[/]")
            try:
                # We call with on_transcript to match the new AudioManager implementation
                self.audio = AudioManager(
                    on_transcript=self.on_transcription_received
                )
                self.audio.start()
            except Exception as e:
                self.console.print(f"[bold red]Error initializing audio manager: {e}[/]")
                return

            # 4. Start Live Dashboard Loop
            layout = self.build_layout()
            
            with Live(layout, console=self.console, refresh_per_second=5, screen=True) as live:
                while self.running:
                    try:
                        # Update dashboard components
                        self.update_layout(layout)
                    except Exception:
                        # Ignore layout/rendering errors (like terminal window being too small or minimized)
                        pass
                    
                    # Check for key presses (non-blocking)
                    if self.kb.kbhit():
                        ch = self.kb.getch()
                        
                        if ch == 'UP':
                            with self.lock:
                                self.answer_scroll_offset -= 3
                        elif ch == 'DOWN':
                            with self.lock:
                                self.answer_scroll_offset += 3
                        elif ch == ' ':
                            # Force trigger response
                            self.trigger_answer()
                        elif ch.lower() == 't':
                            # Toggle auto-answer
                            with self.lock:
                                self.auto_answer = not self.auto_answer
                        elif ch.lower() == 'c':
                            # Clear history
                            with self.lock:
                                self.transcript_history = []
                                self.answer_text = ""
                        elif ch.lower() == 'q' or ch == '\x03': # Q or Ctrl+C
                            self.running = False
                            
                    time.sleep(0.05)
        finally:
            # Cleanup is guaranteed to run even on unhandled exceptions
            self.cleanup()

    def cleanup(self):
        if self.audio:
            self.audio.stop()
        if self.kb:
            self.kb.set_normal_term()
        self.console.print("\n[bold green]Assistant shut down successfully. Good luck with your interview![/]")

if __name__ == "__main__":
    # Use the user's local model 'qwen2.5-coder:7b-instruct'
    assistant = InterviewAssistant(model="qwen2.5-coder:7b-instruct")
    try:
        assistant.start()
    except KeyboardInterrupt:
        pass
