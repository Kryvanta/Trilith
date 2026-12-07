// Trilith. SPDX-License-Identifier: AGPL-3.0-or-later
package dev.kryvanta.trilith

import android.view.KeyEvent
import java.util.concurrent.CopyOnWriteArrayList

/** Android keys and typed characters as Linux key codes, the codes the Mac's virtual keyboard takes. */
object Keys {
    const val ESC = 1
    const val BACKSPACE = 14
    const val TAB = 15
    const val ENTER = 28
    const val CTRL = 29
    const val SHIFT = 42
    const val OPT = 56
    const val SPACE = 57
    const val UP = 103
    const val LEFT = 105
    const val RIGHT = 106
    const val DOWN = 108
    const val CMD = 125

    private val rows = listOf("qwertyuiop" to 16, "asdfghjkl" to 30, "zxcvbnm" to 44)
    private val heldHardwareKeys = LinkedHashSet<Int>()

    fun keyDown(code: Int) {
        synchronized(heldHardwareKeys) { heldHardwareKeys.add(code) }
        TrilithCore.key(code, true)
    }

    fun keyUp(code: Int) {
        synchronized(heldHardwareKeys) { heldHardwareKeys.remove(code) }
        TrilithCore.key(code, false)
    }

    fun releaseAllHeld() {
        val snapshot = synchronized(heldHardwareKeys) {
            if (heldHardwareKeys.isEmpty()) emptyList()
            else heldHardwareKeys.toList().also { heldHardwareKeys.clear() }
        }
        for (code in snapshot) TrilithCore.key(code, false)
        StickyKeys.releaseAll()
    }

    /** ⌃, ⌥ and ⌘ stay down from a tap until the next key or click. */
    object StickyKeys {
        private val held = LinkedHashSet<Int>()
        private val listeners = CopyOnWriteArrayList<() -> Unit>()

        fun addListener(listener: () -> Unit) {
            listeners.addIfAbsent(listener)
        }

        fun removeListener(listener: () -> Unit) {
            listeners.remove(listener)
        }

        @Synchronized
        fun isDown(code: Int): Boolean = code in held

        @Synchronized
        fun toggle(code: Int) {
            if (held.remove(code)) {
                TrilithCore.key(code, false)
            } else {
                held.add(code)
                TrilithCore.key(code, true)
            }
            notifyListeners()
        }

        @Synchronized
        fun releaseAll() {
            if (held.isEmpty()) return
            val snapshot = held.toList()
            held.clear()
            for (code in snapshot) TrilithCore.key(code, false)
            notifyListeners()
        }

        private fun notifyListeners() {
            for (listener in listeners) listener()
        }
    }

    /** A hardware key: Android gives the Linux scan code itself; a few keys only by key code. */
    fun fromEvent(e: KeyEvent): Int {
        if (e.scanCode in 1..255) return e.scanCode
        return when (e.keyCode) {
            KeyEvent.KEYCODE_SHIFT_LEFT -> SHIFT
            KeyEvent.KEYCODE_SHIFT_RIGHT -> 54
            KeyEvent.KEYCODE_CTRL_LEFT -> CTRL
            KeyEvent.KEYCODE_CTRL_RIGHT -> 97
            KeyEvent.KEYCODE_ALT_LEFT -> OPT
            KeyEvent.KEYCODE_ALT_RIGHT -> 100
            KeyEvent.KEYCODE_META_LEFT -> CMD
            KeyEvent.KEYCODE_META_RIGHT -> 126
            KeyEvent.KEYCODE_ENTER -> ENTER
            KeyEvent.KEYCODE_DEL -> BACKSPACE
            KeyEvent.KEYCODE_TAB -> TAB
            KeyEvent.KEYCODE_SPACE -> SPACE
            KeyEvent.KEYCODE_ESCAPE -> ESC
            KeyEvent.KEYCODE_DPAD_UP -> UP
            KeyEvent.KEYCODE_DPAD_DOWN -> DOWN
            KeyEvent.KEYCODE_DPAD_LEFT -> LEFT
            KeyEvent.KEYCODE_DPAD_RIGHT -> RIGHT
            else -> fromChar(e.getUnicodeChar(0).toChar())?.first ?: 0
        }
    }

    /** A typed character: its key, and whether Shift goes with it (a US layout, as the Mac is set up). */
    fun fromChar(c: Char): Pair<Int, Boolean>? {
        val lower = c.lowercaseChar()
        for ((row, first) in rows) {
            val i = row.indexOf(lower)
            if (i >= 0) return Pair(first + i, c.isUpperCase())
        }
        val digits = "1234567890"
        digits.indexOf(c).takeIf { it >= 0 }?.let { return Pair(2 + it, false) }
        "!@#$%^&*()".indexOf(c).takeIf { it >= 0 }?.let { return Pair(2 + it, true) }
        return when (c) {
            ' ' -> Pair(SPACE, false)
            '\n' -> Pair(ENTER, false)
            '\t' -> Pair(TAB, false)
            '-' -> Pair(12, false); '_' -> Pair(12, true)
            '=' -> Pair(13, false); '+' -> Pair(13, true)
            '[' -> Pair(26, false); '{' -> Pair(26, true)
            ']' -> Pair(27, false); '}' -> Pair(27, true)
            ';' -> Pair(39, false); ':' -> Pair(39, true)
            '\'' -> Pair(40, false); '"' -> Pair(40, true)
            ',' -> Pair(51, false); '<' -> Pair(51, true)
            '.' -> Pair(52, false); '>' -> Pair(52, true)
            '/' -> Pair(53, false); '?' -> Pair(53, true)
            '\\' -> Pair(43, false); '|' -> Pair(43, true)
            '`' -> Pair(41, false); '~' -> Pair(41, true)
            else -> null
        }
    }

    fun type(c: Char) {
        val (code, shift) = fromChar(c) ?: return
        if (shift) TrilithCore.key(SHIFT, true)
        TrilithCore.key(code, true)
        TrilithCore.key(code, false)
        if (shift) TrilithCore.key(SHIFT, false)
        StickyKeys.releaseAll()
    }

    fun tap(code: Int) {
        TrilithCore.key(code, true)
        TrilithCore.key(code, false)
        StickyKeys.releaseAll()
    }

    /* Each key held long enough for the 1 ms USB HID poll to read it cleanly without collapsing transitions. */
    fun typeSlowly(text: String, onDone: (() -> Unit)? = null) {
        Thread {
            try {
                for (c in text) {
                    val (code, shift) = fromChar(c) ?: continue
                    if (shift) TrilithCore.key(SHIFT, true).also { Thread.sleep(12L) }
                    TrilithCore.key(code, true)
                    Thread.sleep(22L)
                    TrilithCore.key(code, false)
                    if (shift) Thread.sleep(12L).also { TrilithCore.key(SHIFT, false) }
                    Thread.sleep(16L)
                }
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            } finally {
                StickyKeys.releaseAll()
            }
            onDone?.invoke()
        }.start()
    }
}
