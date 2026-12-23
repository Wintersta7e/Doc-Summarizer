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

    Keys.onReturnPressed: ctrl.toggle()
    Keys.onEnterPressed: ctrl.toggle()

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
            visible: ctrl.visualFocus
        }
    }
}
