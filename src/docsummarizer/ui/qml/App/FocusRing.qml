import QtQuick
import QtQuick.Templates as T
import App

// The keyboard focus indicator: a 2 px ring just inside the control it fills,
// so no neighbour drawn over the control and no clipping parent hides it. It
// starts 1 px in, clear of the control's own border, and on an accent fill it
// draws in the ink made for that fill.
Rectangle {
    id: ring
    // The control it is for, where a click gives that the keyboard too: no ring then.
    property T.Control control: null
    // It had its ring as its screen went out of sight, and gets it again once that is back.
    property bool kept: false
    // Whether the control under the ring is filled with the accent.
    property bool onAccent: false

    visible: ring.control !== null && ring.control.visualFocus
    anchors.fill: parent
    anchors.margins: 1
    color: "transparent"
    radius: 2
    border.width: 2
    border.color: onAccent ? Theme.inkOnAccent : Theme.accent

    Connections {
        target: ring.control
        function onVisibleChanged() {
            if (!ring.control.visible)
                ring.kept = ring.control.visualFocus;
        }
        // Qt gives the keyboard back for no reason it names, which shows no ring.
        function onActiveFocusChanged() {
            if (!ring.control.activeFocus)
                return;
            if (ring.kept && ring.control.focusReason !== Qt.MouseFocusReason)
                ring.control.focusReason = Qt.TabFocusReason;
            ring.kept = false;
        }
    }
}
