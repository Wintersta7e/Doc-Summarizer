pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import App

// The shell's one problem notice, under the top bar on every screen: what went
// wrong, what to do about it, and Dismiss. It stays until dismissed or until
// the bridge says the problem is over. Its words can name files and quote an
// error, so all of it is plain text, and long text is cut to keep the buttons.
Rectangle {
    id: banner
    objectName: "issueBanner"

    // The ConsoleBridge, passed down from the shell.
    required property var bridge
    // A button was pressed; the shell knows where each action leads.
    signal actionTriggered(string id, string arg)

    readonly property var issue: banner.bridge.issue
    readonly property bool shown: banner.issue.kind !== undefined
    readonly property string title: banner.shown ? banner.issue.title : ""
    readonly property string detail: banner.shown ? banner.issue.detail : ""

    visible: banner.shown
    implicitHeight: row.implicitHeight + 20
    color: Theme.block

    Accessible.role: Accessible.AlertMessage
    Accessible.name: banner.detail === "" ? banner.title : banner.title + ". " + banner.detail

    Rectangle {
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: 3
        color: Theme.statusWarn
    }
    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 1
        color: Theme.line2
    }

    RowLayout {
        id: row
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: 22
        anchors.rightMargin: 16
        spacing: 8

        ColumnLayout {
            Layout.fillWidth: true
            Layout.rightMargin: 8
            spacing: 3
            Text {
                Layout.fillWidth: true
                text: banner.title
                textFormat: Text.PlainText
                color: Theme.ink
                font.family: Theme.body
                font.pixelSize: 14
                font.weight: Font.Medium
                wrapMode: Text.Wrap
                maximumLineCount: 2
                elide: Text.ElideRight
            }
            Text {
                Layout.fillWidth: true
                visible: banner.detail !== ""
                text: banner.detail
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.body
                font.pixelSize: 13
                wrapMode: Text.Wrap
                maximumLineCount: 3
                elide: Text.ElideRight
            }
        }
        Repeater {
            model: banner.shown ? banner.issue.actions : []
            ConsoleButton {
                required property var modelData
                objectName: "issueAction_" + modelData.id
                text: modelData.label
                onClicked: banner.actionTriggered(modelData.id, modelData.arg)
            }
        }
        ConsoleButton {
            objectName: "issueDismiss"
            text: "Dismiss"
            onClicked: banner.bridge.dismissIssue()
        }
    }
}
