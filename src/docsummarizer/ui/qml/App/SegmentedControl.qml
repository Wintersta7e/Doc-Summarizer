pragma ComponentBehavior: Bound
import QtQuick
import App

// A segmented control (Brief / Detailed / Structured). Active segment fills
// with the accent; emits selected(value).
Row {
    id: seg
    property var options: []
    // What each option is called on screen; without one it is its own value, capitalised.
    property var labels: []
    property int segmentWidth: 96
    property string current: ""
    signal selected(string value)
    spacing: 0

    Repeater {
        model: seg.options
        delegate: Rectangle {
            id: segment
            required property var modelData
            required property int index
            objectName: seg.objectName + "_" + segment.modelData
            width: seg.segmentWidth
            height: 38
            radius: 2
            color: segment.modelData === seg.current ? Theme.accent : "transparent"
            border.width: 1
            border.color: Theme.line2
            Text {
                id: caption
                anchors.centerIn: parent
                text: seg.labels[segment.index] ?? String(segment.modelData).charAt(0).toUpperCase() + String(segment.modelData).slice(1)
                color: segment.modelData === seg.current ? Theme.inkOnAccent : Theme.navOff
                font.family: Theme.ui
                font.pixelSize: 11
                font.letterSpacing: 0.6
            }
            ClickArea {
                anchors.fill: parent
                name: caption.text
                onAccent: segment.modelData === seg.current
                Accessible.role: Accessible.RadioButton
                Accessible.checkable: true
                Accessible.checked: segment.modelData === seg.current
                onActivated: seg.selected(segment.modelData)
            }
        }
    }
}
