import QtQuick
import QtQuick.Controls.Basic
import App

// An option that is on or off, named by the words beside its switch. Space,
// Return and Enter turn it as a click does.
Switch {
    id: ctrl

    implicitHeight: 38
    leftPadding: 6
    rightPadding: 8
    spacing: 8

    // A key held down turns it once; some systems send a release with every repeat.
    function hold(event: KeyEvent): void {
        event.accepted = event.isAutoRepeat && [Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Select].includes(event.key);
    }
    function press(event: KeyEvent): void {
        if (!event.isAutoRepeat)
            ctrl.toggle();
    }
    Keys.onPressed: event => ctrl.hold(event)
    Keys.onReleased: event => ctrl.hold(event)
    Keys.onReturnPressed: event => ctrl.press(event)
    Keys.onEnterPressed: event => ctrl.press(event)

    indicator: Rectangle {
        x: ctrl.leftPadding
        anchors.verticalCenter: parent.verticalCenter
        width: 34
        height: 18
        radius: 9
        color: ctrl.checked ? Theme.accent : "transparent"
        border.width: 1
        border.color: ctrl.checked ? Theme.accent : Theme.dim
        Rectangle {
            x: 4 + ctrl.visualPosition * (parent.width - width - 8)
            anchors.verticalCenter: parent.verticalCenter
            width: 10
            height: 10
            radius: 5
            color: ctrl.checked ? Theme.inkOnAccent : Theme.dim
        }
    }
    contentItem: Text {
        leftPadding: ctrl.indicator.width + ctrl.spacing
        text: ctrl.text
        color: ctrl.checked ? Theme.ink : Theme.navOff
        font.family: Theme.ui
        font.pixelSize: 11
        font.letterSpacing: 0.6
        verticalAlignment: Text.AlignVCenter
    }
    background: Item {
        FocusRing {
            control: ctrl
        }
    }
}
