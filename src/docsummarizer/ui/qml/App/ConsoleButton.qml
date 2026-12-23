import QtQuick
import QtQuick.Controls.Basic
import App

// Console button: ghost (transparent + 1px ring) by default, or `primary` (accent
// gradient fill). Replaces the bare gray Controls.Basic chrome.
Button {
    id: ctrl
    property bool primary: false
    // Whether a key was last at work here: it pressed the button, or Tab came to it.
    property bool keyed: false

    function noteKey(event: KeyEvent): void {
        const works = [Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Select].includes(event.key);
        if (!works && ![Qt.Key_Tab, Qt.Key_Backtab].includes(event.key))
            return;
        // A key held down has done its work already, perhaps on the control before this one.
        if (works && event.isAutoRepeat)
            event.accepted = true;
        ctrl.keyed = true;
        ctrl.focusReason = Qt.TabFocusReason;
    }
    Keys.onPressed: event => ctrl.noteKey(event)
    // Tab is pressed on the control before this one, and let go here.
    Keys.onReleased: event => ctrl.noteKey(event)
    onFocusReasonChanged: {
        if (ctrl.focusReason === Qt.MouseFocusReason)
            ctrl.keyed = false;
    }
    // A click on a button that has the keyboard already leaves its focus reason as it was.
    PointHandler {
        acceptedButtons: Qt.AllButtons
        onActiveChanged: {
            if (active)
                ctrl.keyed = false;
        }
    }

    implicitHeight: 34
    leftPadding: 18
    rightPadding: 18

    background: Rectangle {
        radius: 2
        color: "transparent"
        border.width: ctrl.primary ? 0 : 1
        border.color: Theme.line2
        opacity: ctrl.enabled ? (ctrl.down ? 0.85 : 1.0) : 0.4

        GlowEffect {
            anchors.fill: parent
            anchors.margins: -7
            visible: ctrl.primary
            z: -1
            intensity: 0.4
        }

        // Accent gradient fill for the primary variant (child rect avoids the
        // conditional-gradient-null gotcha on the parent).
        Rectangle {
            anchors.fill: parent
            radius: 2
            visible: ctrl.primary
            gradient: Gradient {
                GradientStop {
                    position: 0.0
                    color: Theme.accent
                }
                GradientStop {
                    position: 1.0
                    color: Theme.accentDeep
                }
            }
        }

        FocusRing {
            control: ctrl
            onAccent: ctrl.primary
        }
    }
    contentItem: Text {
        text: ctrl.text
        color: ctrl.primary ? Theme.inkOnAccent : Theme.label
        opacity: ctrl.enabled ? 1.0 : 0.6
        font.family: Theme.ui
        font.pixelSize: 11
        font.weight: Font.Medium
        font.letterSpacing: 0.6
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
}
